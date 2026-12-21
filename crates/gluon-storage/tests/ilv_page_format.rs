//! Slice IL1 (design 06 revision 7, §I.2.3 and §I.8): the ILV key-page
//! format, read by both parsers at every SIMD level, and its goldens.
//!
//! **Goldens.** Each case is one key page of an ILV table written by the
//! independent encoder of `tests/ilv_page_util` (no engine code), in four
//! variants: with and without `NO_VEND` (the value heap is empty in the
//! `NO_VEND` variants; the others hold an inline value, and in `ilv-back1`
//! a large reference), and with `seq_w` 0 and 8. Its file
//! `tests/golden/gb2/<case>.txt` holds, per variant, the header numbers,
//! the XXH3-64 (seed 0) of the key page and of each covered value page.
//! The files were written once by the test-author's encoder (`GLUON_BLESS=1
//! scripts/heavy cargo test -p gluon-storage --release --test
//! ilv_page_format goldens_match`) and are frozen: only an maintainer
//! commit that names a format change may change them.
//!
//! | Case | `p` | `p − base` | `head` | `rend[n-1]` | `covered` | `run_pages` |
//! |---|---|---|---|---|---|---|
//! | `ilv-head0` | 0 | — (`base = p + 1`) | 0 | 6,800 | 2 | 2 |
//! | `ilv-back1` | 3 | 1 | 1,000 | 8,513 | 3 | 2 |
//! | `ilv-back16` | 17 | 16 | 3,000 | 1,096 (ends on the page end) | 1 | 0 |
//! | `ilv-range64` | 2 | 1 | 4,095 | 258,049 (ends on the page end) | 64 | 63 |
//! | `ilv-head0-range64` | 0 | — | 0 | 262,144 | 64 | 64 |
//! | `ilv-norun` | 4 | no head (no `HAS_RUN`) | — | — | — | 0 |
//!
//! `ilv-back16` ends with a key of `FF` bytes. Every page sits in a group
//! region of exactly `p + run_pages + 1` pages (its last covered page is
//! the region's last page).
//!
//! **What each golden pins**, by every parser (`parse_key_page`;
//! `validate_key_page` and `KeyPageView::parse_with_kernels` at every
//! level; `KeyPageView::trusted` on the verified bytes): the page is
//! accepted under a context with `ilv: true`; its entries read back (keys,
//! seqs, kinds, inline bytes, run lengths, large references) and agree
//! across parsers; `run_pages()` is the own pages and `run_len()` is
//! `rend[n-1]`; `ilv()` is `(base, head, covered)` (`None` without a run);
//! `covered_page(j)` is the page map of I4 and `covered_hash(j)` the XXH3-64
//! of covered page `j`, `None` from `covered` on.
//!
//! A sanity test (green at the red commit) checks the encoder's shared
//! bytes: the same entries written as a runs table's page are accepted by
//! today's parsers and read back.

mod ilv_page_util;

use std::fmt::Write as _;
use std::path::PathBuf;

use ilv_page_util::*;

// ───────────────────────────── cases ─────────────────────────────

struct Case {
    name: &'static str,
    p: u32,
    /// `p − base`; 0 means `head == 0` and `base = p + 1`.
    back: u32,
    head: u16,
    runs: &'static [usize],
    /// Expected, from the table in the module doc.
    covered: usize,
    run_pages: usize,
    /// A large entry in the variants with a value heap.
    large: bool,
    /// The last key is `FF FF FF FF FF`.
    ff_key: bool,
}

const CASES: [Case; 6] = [
    Case {
        name: "ilv-head0",
        p: 0,
        back: 0,
        head: 0,
        runs: &[600, 1500, 4000, 700],
        covered: 2,
        run_pages: 2,
        large: false,
        ff_key: false,
    },
    Case {
        name: "ilv-back1",
        p: 3,
        back: 1,
        head: 1000,
        runs: &[5000, 3000, 513],
        covered: 3,
        run_pages: 2,
        large: true,
        ff_key: false,
    },
    Case {
        name: "ilv-back16",
        p: 17,
        back: 16,
        head: 3000,
        runs: &[513, 583],
        covered: 1,
        run_pages: 0,
        large: false,
        ff_key: true,
    },
    Case {
        name: "ilv-range64",
        p: 2,
        back: 1,
        head: 4095,
        runs: &[65_536, 65_536, 65_536, 61_441],
        covered: 64,
        run_pages: 63,
        large: false,
        ff_key: false,
    },
    Case {
        name: "ilv-head0-range64",
        p: 0,
        back: 0,
        head: 0,
        runs: &[65_536, 65_536, 65_536, 65_536],
        covered: 64,
        run_pages: 64,
        large: false,
        ff_key: false,
    },
    Case {
        name: "ilv-norun",
        p: 4,
        back: 0,
        head: 0,
        runs: &[],
        covered: 0,
        run_pages: 0,
        large: false,
        ff_key: true,
    },
];

/// `(lean, seq_w)` of the four variants.
const VARIANTS: [(bool, usize); 4] = [(false, 0), (false, 8), (true, 0), (true, 8)];

/// The entries of `c`'s variant: each run value preceded by a filler that
/// cycles through an inline value (10 bytes, or empty when `lean`), a
/// tombstone and an empty inline value; then a large entry (`c.large`, not
/// `lean`) and the `FF` key (`c.ff_key`, a tombstone).
fn entries(c: &Case, lean: bool, seq_w: usize) -> Vec<Ent> {
    let mut g = Mix(0x11_6B20 ^ c.name.len() as u64 ^ (u64::from(c.p) << 8));
    let mut vs: Vec<V> = Vec::new();
    let filler = |i: usize, g: &mut Mix| match i % 3 {
        0 if !lean => V::Inline(g.bytes(10)),
        0 | 2 => V::Inline(Vec::new()),
        _ => V::Tomb,
    };
    for (i, &len) in c.runs.iter().enumerate() {
        vs.push(filler(i, &mut g));
        vs.push(V::Run(g.bytes(len)));
    }
    if c.runs.is_empty() {
        for i in 0..4 {
            vs.push(filler(i, &mut g));
        }
    }
    let mut es: Vec<Ent> = vs
        .into_iter()
        .enumerate()
        .map(|(i, v)| ent(format!("ilv/{}/{i:03}", c.name).as_bytes(), 0, v))
        .collect();
    if c.large && !lean {
        es.push(large_entry(
            format!("ilv/{}/zz-large", c.name).as_bytes(),
            0,
        ));
    }
    if c.ff_key {
        es.push(ent(&[0xFF; 5], 0, V::Tomb));
    }
    let n = es.len();
    for (i, e) in es.iter_mut().enumerate() {
        e.seq = match seq_w {
            0 => 77,
            // Span above 2^32: entry 0 is the newest.
            8 if i == 0 => 100 + (1 << 40),
            8 => 100 + (n - i) as u64,
            w => panic!("test bug: seq_w {w}"),
        };
    }
    es
}

fn spec(c: &Case, lean: bool, seq_w: usize) -> PageSpec {
    let mut s = PageSpec::new(c.p, entries(c, lean, seq_w)).at(c.back, c.head);
    s.lean = lean;
    s
}

fn variant_name(c: &Case, lean: bool, seq_w: usize) -> String {
    format!("{} (no_vend={lean}, seq_w={seq_w})", c.name)
}

/// Every golden variant: its name, spec, encoding and context (`ilv:
/// true`, `group_pages` = `p + run_pages + 1`).
fn goldens() -> Vec<(String, PageSpec, Encoded, TableContext)> {
    let mut out = Vec::new();
    for c in &CASES {
        for (lean, seq_w) in VARIANTS {
            let s = spec(c, lean, seq_w);
            let e = encode(&s);
            let cx = ctx(true, s.last_page() + 1);
            out.push((variant_name(c, lean, seq_w), s, e, cx));
        }
    }
    out
}

// ───────────────────────────── golden files ─────────────────────────────

fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gb2")
        .join(format!("{name}.txt"))
}

fn hex16(x: u64) -> String {
    format!("{x:016x}")
}

fn render(c: &Case) -> String {
    let mut out = String::new();
    out.push_str(
        "# gluon GB2 golden file, ILV key pages (slice IL1, design 06 §I.2.3). Written by the\n\
         # test's own encoder (tests/ilv_page_util); GLUON_BLESS=1 rewrites it. Only an\n\
         # maintainer commit that names the format change may change it.\n",
    );
    writeln!(out, "case {}", c.name).unwrap();
    writeln!(
        out,
        "object store_uuid={} origin_shard={} object_id={:#018x} nonce={:#018x}",
        ID.store_uuid
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        ID.origin_shard,
        ID.object_id,
        ID.nonce
    )
    .unwrap();
    writeln!(out, "cutoffs C={C} O={O}").unwrap();
    for (lean, seq_w) in VARIANTS {
        let s = spec(c, lean, seq_w);
        let e = encode(&s);
        let o = e.offs;
        writeln!(out, "variant no_vend={lean} seq_w={seq_w}").unwrap();
        let head = if o.head_off != 0 {
            format!("base={} head={} covered={}", s.base, s.head, s.covered())
        } else {
            "no-head".to_string()
        };
        writeln!(
            out,
            "page p={} flags={:#06x} n={} seq_w={} rend_off={:#x} kheap_off={:#x} rhash_off={:#x} {head} run_pages={} run_len={} group_pages={}",
            s.page_no,
            e.flags,
            o.n,
            o.seq_w,
            o.rend_off,
            o.kheap_off,
            o.rhash_off,
            o.run_pages,
            s.run_len(),
            s.last_page() + 1
        )
        .unwrap();
        writeln!(out, "key {}", hex16(xxh3(&e.page, 0))).unwrap();
        for (j, (no, pg)) in e.value_pages.iter().enumerate() {
            writeln!(out, "value {j:02} page={no:05} {}", hex16(xxh3(pg, 0))).unwrap();
        }
    }
    out
}

/// The encoder's bytes equal the frozen files. Green at the red commit:
/// it pins the test's encoder, so the goldens cannot drift with the code.
#[test]
fn goldens_match_the_frozen_files() {
    let bless = std::env::var("GLUON_BLESS").is_ok_and(|v| v == "1");
    for c in &CASES {
        let text = render(c);
        let path = golden_path(c.name);
        if bless {
            std::fs::write(&path, &text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            continue;
        }
        let want = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{}: {e} (not blessed?)", path.display()));
        assert!(
            want == text,
            "{}: the encoder's bytes differ from the frozen golden {}:\n--- want\n{want}\n--- got\n{text}",
            c.name,
            path.display()
        );
    }
}

/// The cases have the shapes §I.8 lists, read from the raw bytes (green at
/// the red commit: it checks the encoder against the case table).
#[test]
fn golden_cases_have_the_listed_shapes() {
    for c in &CASES {
        for (lean, seq_w) in VARIANTS {
            let what = variant_name(c, lean, seq_w);
            let s = spec(c, lean, seq_w);
            let e = encode(&s);
            let b = &e.page;
            let flags = le16(b, 0x02);
            assert_ne!(flags & FLAG_ILV, 0, "{what}: FLAG_ILV");
            assert_eq!(flags & NO_VEND != 0, lean, "{what}: NO_VEND");
            assert_eq!(usize::from(b[0x08]), seq_w, "{what}: seq_w");
            assert_eq!(usize::from(le16(b, 0x16)), c.run_pages, "{what}: run_pages");
            assert_eq!(s.covered(), c.covered, "{what}: covered");
            assert_eq!(flags & HAS_RUN != 0, !c.runs.is_empty(), "{what}: HAS_RUN");
            if c.runs.is_empty() {
                assert_eq!(e.offs.head_off, 0, "{what}: a head without a run");
                assert_eq!(le16(b, 0x2C), 0, "{what}: rend_off");
                assert_eq!(le16(b, 0x2E), 0, "{what}: rhash_off");
                continue;
            }
            let n = e.offs.n;
            let r = usize::from(le16(b, 0x2C));
            assert_eq!(e.offs.head_off, r + 4 * n, "{what}: the head follows rend");
            assert_eq!(le32(b, r + 4 * n), s.base, "{what}: base");
            assert_eq!(le16(b, r + 4 * n + 4), c.head, "{what}: head");
            assert_eq!(le16(b, r + 4 * n + 6), 0, "{what}: reserved");
            assert_eq!(
                usize::from(le16(b, 0x0E)),
                align8(r + 4 * n + 8),
                "{what}: kheap_off after rend and the head"
            );
            assert_eq!(e.offs.rhash_count, c.covered, "{what}: rhash entries");
            assert_eq!(e.value_pages.len(), c.covered, "{what}: covered pages");
            if c.back == 0 {
                assert_eq!(s.base, c.p + 1, "{what}: base with head 0");
            } else {
                assert_eq!(c.p - s.base, c.back, "{what}: p − base");
            }
        }
    }
    // The end-of-page boundaries the table names.
    assert_eq!((3000 + 513 + 583) % PAGE, 0);
    assert_eq!((4095 + 3 * 65_536 + 61_441) % PAGE, 0);
}

// ───────────────────────────── reading the goldens ─────────────────────────────

/// Every parser at every level accepts every golden variant.
#[test]
fn goldens_are_accepted_by_both_parsers_at_every_level() {
    for (what, s, e, cx) in goldens() {
        accept(&e.page, s.page_no, &cx, &what);
    }
}

/// What every reader must answer for `s` (see the module doc).
fn expect_range(s: &PageSpec) -> Option<IlvRange> {
    s.has_run().then(|| IlvRange {
        base: s.base,
        head: s.head,
        covered: s.covered() as u32,
    })
}

/// The read-back checks shared by every reader: `ilv`, `covered_page`,
/// `covered_hash` through closures over the reader.
fn check_range(
    what: &str,
    s: &PageSpec,
    e: &Encoded,
    ilv: &dyn Fn() -> Option<IlvRange>,
    page: &dyn Fn(u32) -> Option<u32>,
    hash: &dyn Fn(u32) -> Option<u64>,
) {
    assert_eq!(ilv(), expect_range(s), "{what}: ilv()");
    let covered = s.covered() as u32;
    for j in 0..covered {
        let (no, pg) = &e.value_pages[j as usize];
        assert_eq!(page(j), Some(*no), "{what}: covered_page({j})");
        assert_eq!(
            page(j),
            Some(s.covered_page(j as usize)),
            "{what}: covered_page({j}) is the page map"
        );
        assert_eq!(
            hash(j),
            Some(xxh3(pg, SEED_FILE)),
            "{what}: covered_hash({j})"
        );
    }
    for j in [covered, covered + 1, 64, 65, u32::MAX] {
        assert_eq!(page(j), None, "{what}: covered_page({j}) past the range");
        assert_eq!(hash(j), None, "{what}: covered_hash({j}) past the range");
    }
}

/// The entries of `s`, as a parser must return them.
fn check_entries(what: &str, s: &PageSpec, page: &PageBuf, got: &[PageEntry]) {
    assert_eq!(got.len(), s.entries.len(), "{what}: entry count");
    let mut rend = 0usize;
    for (i, (g, w)) in got.iter().zip(&s.entries).enumerate() {
        // `rend[i−1]`: the run bytes of the entries before `i`.
        let rend_before = rend;
        rend += w.v.run_len();
        assert_eq!(g.key, w.key, "{what}: entry {i}: key");
        assert_eq!(g.seq, w.seq, "{what}: entry {i}: seq");
        assert_eq!(g.kind, w.v.kind(), "{what}: entry {i}: kind");
        assert_eq!(g.same_key, w.same_key, "{what}: entry {i}: same_key");
        match (&w.v, g.value) {
            (V::Tomb, ValueLoc::None) => {}
            (V::Inline(v), ValueLoc::Inline { start, end }) => {
                assert_eq!(
                    &page[start..end],
                    v.as_slice(),
                    "{what}: entry {i}: inline bytes"
                );
            }
            // §I.2.3 places entry i's bytes at `head + rend[i−1]` of the
            // covered pages. Review round 1 ruling: `ValueLoc::Run` is
            // `rend[i−1]..rend[i]` (`0..rend[0]` for entry 0) on every page,
            // ILV or not; `head` is not added (readers add it).
            (V::Run(v), ValueLoc::Run { start, end }) => {
                assert_eq!(
                    (end - start) as usize,
                    v.len(),
                    "{what}: entry {i}: run length"
                );
                assert_eq!(
                    (start as usize, end as usize),
                    (rend_before, rend_before + v.len()),
                    "{what}: entry {i}: ValueLoc::Run is not rend[i-1]..rend[i] (head {})",
                    s.head
                );
            }
            (
                V::Large {
                    first_page,
                    len,
                    check,
                },
                ValueLoc::Large(r),
            ) => {
                assert_eq!(
                    (r.first_page, r.len, r.check),
                    (*first_page, *len, *check),
                    "{what}: entry {i}: large reference"
                );
            }
            (w, g) => panic!("{what}: entry {i}: {g:?} for {w:?}"),
        }
    }
}

/// Both parsers, at every level, and the trusted view, read every golden
/// back: entries, flags, `run_pages`, `run_len`, and the ILV range.
#[test]
fn goldens_read_back_by_both_parsers() {
    for (what, s, e, cx) in goldens() {
        let p = s.page_no;
        let kp = parse_key_page(&e.page, p, &cx)
            .unwrap_or_else(|err| panic!("{what}: parse_key_page: {err}"));
        let w = format!("{what}: parse_key_page");
        assert_eq!(kp.page_no(), p, "{w}: page_no");
        assert_eq!(kp.flags(), e.flags, "{w}: flags");
        assert_eq!(kp.run_pages() as usize, e.offs.run_pages, "{w}: run_pages");
        assert_eq!(kp.run_len() as usize, s.run_len(), "{w}: run_len");
        check_entries(&w, &s, &e.page, kp.entries());
        check_range(&w, &s, &e, &|| kp.ilv(), &|j| kp.covered_page(j), &|j| {
            kp.covered_hash(j)
        });
        for k in levels() {
            let lv = k.level();
            for trusted in [false, true] {
                let v = if trusted {
                    KeyPageView::trusted(&e.page, p, k)
                } else {
                    KeyPageView::parse_with_kernels(&e.page, p, &cx, k)
                        .unwrap_or_else(|err| panic!("{what}: KeyPageView at {lv}: {err}"))
                };
                let w = format!(
                    "{what}: {} view at {lv}",
                    if trusted { "trusted" } else { "verified" }
                );
                assert_eq!(v.len(), s.entries.len(), "{w}: len");
                assert_eq!(v.flags(), e.flags, "{w}: flags");
                assert_eq!(v.run_pages() as usize, e.offs.run_pages, "{w}: run_pages");
                assert_eq!(v.run_len() as usize, s.run_len(), "{w}: run_len");
                let got: Vec<PageEntry> = (0..v.len()).map(|i| v.entry(i)).collect();
                check_entries(&w, &s, &e.page, &got);
                assert_eq!(
                    got,
                    kp.entries(),
                    "{w}: entries differ from parse_key_page's"
                );
                check_range(&w, &s, &e, &|| v.ilv(), &|j| v.covered_page(j), &|j| {
                    v.covered_hash(j)
                });
            }
        }
    }
}

/// A runs table's page has no ILV range: `ilv()`, `covered_page` and
/// `covered_hash` are `None` on it, through every reader.
#[test]
fn runs_pages_have_no_ilv_range() {
    for c in &CASES {
        for (lean, seq_w) in VARIANTS {
            let what = format!("{} as a runs page", variant_name(c, lean, seq_w));
            let mut s = spec(c, lean, seq_w);
            s.ilv = false;
            let e = encode(&s);
            let cx = ctx(false, s.last_page() + 1);
            let kp = parse_key_page(&e.page, s.page_no, &cx)
                .unwrap_or_else(|err| panic!("{what}: parse_key_page: {err}"));
            assert_eq!(kp.ilv(), None, "{what}: parse_key_page ilv()");
            assert_eq!(kp.covered_page(0), None, "{what}: covered_page(0)");
            assert_eq!(kp.covered_hash(0), None, "{what}: covered_hash(0)");
            for k in levels() {
                let v = KeyPageView::parse_with_kernels(&e.page, s.page_no, &cx, k)
                    .unwrap_or_else(|err| panic!("{what}: KeyPageView: {err}"));
                assert_eq!(v.ilv(), None, "{what}: view ilv() at {}", k.level());
                assert_eq!(v.covered_page(0), None, "{what}: view covered_page(0)");
                assert_eq!(v.covered_hash(0), None, "{what}: view covered_hash(0)");
            }
        }
    }
}

/// Encoder sanity (green at the red commit): the golden entries written as
/// a runs table's page (no `FLAG_ILV`, no head, `rhash` by run pages) are
/// accepted by today's parsers at every level under `ilv: false`, and read
/// back. This checks every byte the encoder shares with the ILV pages
/// against the code as it stands.
#[test]
fn encoder_sanity_runs_pages_are_accepted_today() {
    for c in &CASES {
        for (lean, seq_w) in VARIANTS {
            let what = format!("{} as a runs page", variant_name(c, lean, seq_w));
            let mut s = spec(c, lean, seq_w);
            s.ilv = false;
            let e = encode(&s);
            let cx = ctx(false, s.last_page() + 1);
            accept(&e.page, s.page_no, &cx, &what);
            let kp = parse_key_page(&e.page, s.page_no, &cx).unwrap();
            check_entries(&what, &s, &e.page, kp.entries());
            assert_eq!(
                kp.run_pages() as usize,
                s.run_len().div_ceil(PAGE),
                "{what}"
            );
            for (j, (_, pg)) in e.value_pages.iter().enumerate() {
                kp.verify_run_page(j as u32, pg)
                    .unwrap_or_else(|err| panic!("{what}: run page {j}: {err}"));
            }
        }
    }
}

// ───────────────────────────── a full page ─────────────────────────────

/// An ILV page whose `rhash` ends exactly at `0xFE8` (the last byte of the
/// payload) is accepted: the head's 8 bytes and `covered` entries are all
/// counted, and nothing more. With `head > 0` and `head == 0`.
#[test]
fn an_ilv_page_filled_to_the_payload_end_is_accepted() {
    for (what, base) in [
        ("head > 0", PageSpec::new(9, Vec::new()).at(2, 1000)),
        ("head == 0", PageSpec::new(9, Vec::new()).at(0, 0)),
    ] {
        let s = fill_to_end(base, None);
        let e = encode(&s);
        assert_eq!(e.offs.end, PAYLOAD_END, "test bug: {what}: not full");
        let cx = ctx(true, s.last_page() + 1);
        accept(&e.page, s.page_no, &cx, &format!("full page, {what}"));
    }
}
