//! Slice CB, C4 (design 06 §3.1 and §I.8): the key-page format of packed
//! values, read by both parsers at every SIMD level, its goldens, and the
//! builder's test hook. The interface under test is listed in
//! `tests/compress_page_util/mod.rs`.
//!
//! **Goldens.** Each case is one key page written by the independent
//! encoder of `tests/compress_page_util` (no engine code; the packed bytes
//! from simdlz directly, so they are tied to the pinned simdlz revision,
//! `vendor/simdlz/REVISION`). Its file `tests/golden/gb2/<case>.txt` holds
//! the header numbers, the trailer `codec`/`dict`, `aux`, the XXH3-64
//! (seed 0) of the key page and of each value page, and the dictionary's
//! `dict_id`. Written once by the test-author's encoder (`GLUON_BLESS=1
//! scripts/heavy cargo test -p gluon-storage --release --test
//! compress_fmt_golden goldens_match`) and frozen like every gb2 golden.
//! `(C, O)` = (512, 0) everywhere.
//!
//! | Case | Layout | `dict` | Kinds |
//! |---|---|---|---|
//! | `cb-inline-dict1` | runs, `p` 0 | 1 | 0, 2 (raw 1,500, 65,536, an `FF` key), 1, 0 at `C` |
//! | `cb-inline-nodict` | the same values packed with no dictionary | 0 | as above |
//! | `cb-run` | runs, `p` 0 | 1 | 4, 5 (stored > `C`), 5 (an older version, stored ≤ `C` but > `O`), 2, 0 |
//! | `cb-ilv-head0` | ILV, `p` 0, `head` 0 | 1 | 0, 2, 4, 5, 1, 5 |
//! | `cb-ilv-back1-lean` | ILV, `p` 3, one back, `head` 1,000, `NO_VEND` | 1 | 1, 4, 5, 5 (older version) |
//!
//! **What each golden pins** (C4's acceptance): every parser
//! (`parse_key_page`; `validate_key_page` and `KeyPageView::parse_with_kernels`
//! at every level; `KeyPageView::trusted`) accepts the page; its entries
//! read back with kinds `PackedValue` (a `ValueLoc::Inline` of the stored
//! bytes) and `PackedRun` (a `ValueLoc::Run` of `rend[i-1]..rend[i]`);
//! `codec()` is 1 and `dict()` the slot; `ALL_PLAIN` is clear (a page of
//! inline packed values does not set it); the stored bytes decode, through
//! `ValueDecoder` with the slot's dictionary, to the raw value. The
//! builder's hook (`GroupBuilder::set_dict`, `add_packed`) writes the same
//! bytes for the cases at page 0.
//!
//! Green at the red commit: the frozen files match the encoder, the cases
//! have the listed shapes, and the builder-parity harness reproduces the
//! encoder's bytes on the cases' codec-0 twins (packed bytes stored plain),
//! so a red parity test is the hook's, not the harness's.

mod compress_page_util;
mod ilv_page_util;

use std::fmt::Write as _;
use std::path::PathBuf;

use compress_page_util::*;
use gluon_storage::key::Kind;

const C: usize = 512;
const O: usize = 0;

// ───────────────────────────── cases ─────────────────────────────

struct Golden {
    name: &'static str,
    spec: PageSpec,
    dict: Option<Vec<u8>>,
    /// The raw value of each packed entry.
    raws: Vec<Option<Vec<u8>>>,
}

impl Golden {
    fn ctx(&self) -> TableContext {
        let codec = match &self.dict {
            Some(d) => codec_one(dict_id_of(d)),
            None => codec_nodict(),
        };
        ctx(self.spec.ilv, self.spec.last_page() + 1, C, O, codec)
    }

    fn table_dict(&self) -> TableDict {
        match &self.dict {
            Some(d) => TableDict::new(d).expect("the test dictionary"),
            None => TableDict::none(),
        }
    }
}

/// Builds a case's entries; a packed value is placed by its stored length
/// against `lim` (`C`, or `O` for an older version): kind 2 at or under,
/// kind 5 above (§3.1).
struct B {
    g: Mix,
    dict: Option<Vec<u8>>,
    es: Vec<Ent>,
    raws: Vec<Option<Vec<u8>>>,
}

impl B {
    fn new(seed: u64, dict: bool) -> B {
        B {
            g: Mix(seed),
            dict: dict.then(dict_bytes),
            es: Vec::new(),
            raws: Vec::new(),
        }
    }

    fn push(&mut self, key: &[u8], seq: u64, same: bool, v: V, raw: Option<Vec<u8>>) {
        let mut e = ent(key, seq, v);
        e.same_key = same;
        self.es.push(e);
        self.raws.push(raw);
    }

    fn inline(&mut self, key: &[u8], seq: u64, len: usize) {
        let v = text(&mut self.g, len);
        self.push(key, seq, false, V::Inline(v), None);
    }

    fn tomb(&mut self, key: &[u8], seq: u64) {
        self.push(key, seq, false, V::Tomb, None);
    }

    fn run(&mut self, key: &[u8], seq: u64, len: usize) {
        let v = self.g.bytes(len);
        self.push(key, seq, false, V::Run(v), None);
    }

    fn packed(&mut self, key: &[u8], seq: u64, same: bool, raw: Vec<u8>) {
        let stored = pack(&raw, self.dict.as_deref());
        let lim = if same { O } else { C };
        let v = if stored.len() <= lim {
            V::Packed(stored)
        } else {
            V::PackedRun(stored)
        };
        self.push(key, seq, same, v, Some(raw));
    }

    /// A small packed value: `head` bytes of text, then a repeated phrase.
    fn small(&mut self, key: &[u8], seq: u64, raw_len: usize, head: usize) {
        let mut raw = text(&mut self.g, head);
        raw.extend(repetitive(raw_len - head));
        self.packed(key, seq, false, raw);
    }

    /// A large packed value: `noise` incompressible bytes, then text.
    fn large(&mut self, key: &[u8], seq: u64, same: bool, raw_len: usize, noise: usize) {
        let mut raw = self.g.bytes(noise);
        raw.extend(text(&mut self.g, raw_len - noise));
        self.packed(key, seq, same, raw);
    }

    fn done(self, name: &'static str, mut spec_of: impl FnMut(Vec<Ent>) -> PageSpec) -> Golden {
        let mut spec = spec_of(self.es);
        if let Some(d) = &self.dict {
            spec = spec.with_dict(1, dict_id_of(d));
        }
        Golden {
            name,
            spec,
            dict: self.dict,
            raws: self.raws,
        }
    }
}

fn inline_case(name: &'static str, dict: bool) -> Golden {
    let mut b = B::new(0xCB_0001, dict);
    b.inline(b"cb/i/000", 100, 40);
    b.small(b"cb/i/001", 101, 1500, 120);
    b.tomb(b"cb/i/002", 102);
    b.packed(b"cb/i/003", 103, false, repetitive(65_536));
    b.inline(b"cb/i/004", 104, C);
    b.small(b"cb/i/005", 105, 600, 60);
    b.small(&[0xFF; 5], 106, 2000, 100);
    b.done(name, |es| PageSpec::runs(0, es))
}

fn run_case() -> Golden {
    let mut b = B::new(0xCB_0002, true);
    b.run(b"cb/r/000", 200, 3000);
    b.large(b"cb/r/001", 210, false, 20_000, 1000);
    // An older version: its cutoff is `O` = 0, so even a short packed
    // value goes out of line (kind 5 with a step of a few bytes).
    let mut raw = text(&mut b.g, 40);
    raw.extend(repetitive(400));
    b.packed(b"cb/r/001", 209, true, raw);
    b.small(b"cb/r/002", 211, 1000, 80);
    b.large(b"cb/r/003", 212, false, 65_536, 2000);
    b.inline(b"cb/r/004", 213, 20);
    b.done("cb-run", |es| PageSpec::runs(0, es))
}

fn ilv_head0_case() -> Golden {
    let mut b = B::new(0xCB_0003, true);
    b.inline(b"cb/h/000", 300, 30);
    b.small(b"cb/h/001", 301, 900, 70);
    b.run(b"cb/h/002", 302, 1500);
    b.large(b"cb/h/003", 303, false, 6000, 700);
    b.tomb(b"cb/h/004", 304);
    b.large(b"cb/h/005", 305, false, 3000, 600);
    b.done("cb-ilv-head0", |es| PageSpec::ilv(0, es, 0, 0))
}

fn ilv_back1_case() -> Golden {
    let mut b = B::new(0xCB_0004, true);
    b.tomb(b"cb/b/000", 400);
    b.run(b"cb/b/001", 401, 700);
    b.large(b"cb/b/002", 403, false, 9000, 900);
    let mut raw = text(&mut b.g, 30);
    raw.extend(repetitive(300));
    b.packed(b"cb/b/002", 402, true, raw);
    b.done("cb-ilv-back1-lean", |es| {
        let mut s = PageSpec::ilv(3, es, 1, 1000);
        s.lean = true;
        s
    })
}

fn goldens() -> Vec<Golden> {
    vec![
        inline_case("cb-inline-dict1", true),
        inline_case("cb-inline-nodict", false),
        run_case(),
        ilv_head0_case(),
        ilv_back1_case(),
    ]
}

// ───────────────────────────── golden files ─────────────────────────────

fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gb2")
        .join(format!("{name}.txt"))
}

fn render(c: &Golden) -> String {
    let s = &c.spec;
    let e = encode(s);
    let o = e.offs;
    let mut out = String::new();
    out.push_str(
        "# gluon GB2 golden file, key pages with packed values (slice CB C4, design 06 §3.1,\n\
         # §I.8). Written by the test's own encoder (tests/compress_page_util) with simdlz\n\
         # 890ba40; GLUON_BLESS=1 rewrites it. Only an maintainer commit that names the\n\
         # format change may change it.\n",
    );
    writeln!(out, "case {}", c.name).unwrap();
    writeln!(out, "cutoffs C={C} O={O}").unwrap();
    match &c.dict {
        Some(d) => writeln!(
            out,
            "dict slot=1 len={} dict_id={:016x}",
            d.len(),
            dict_id_of(d)
        ),
        None => writeln!(out, "dict none"),
    }
    .unwrap();
    let head = if o.head_off != 0 {
        format!("base={} head={} covered={}", s.base, s.head, s.covered())
    } else {
        "no-head".to_string()
    };
    writeln!(
        out,
        "page p={} flags={:#06x} n={} seq_w={} vend_off={:#x} rend_off={:#x} kheap_off={:#x} vheap_off={:#x} vheap_len={} rhash_off={:#x} {head} run_pages={} run_len={} group_pages={}",
        s.page_no,
        e.flags,
        o.n,
        o.seq_w,
        o.vend_off,
        o.rend_off,
        o.kheap_off,
        o.vheap_off,
        o.vheap_len,
        o.rhash_off,
        o.run_pages,
        s.run_len(),
        s.last_page() + 1
    )
    .unwrap();
    writeln!(
        out,
        "trailer codec={} dict={} aux={:#010x}",
        s.codec(),
        s.dict_written(),
        s.aux()
    )
    .unwrap();
    let kinds: Vec<String> = s
        .entries
        .iter()
        .map(|e| format!("{}:{}", e.v.code(), e.v.stored().len()))
        .collect();
    writeln!(out, "kinds {}", kinds.join(" ")).unwrap();
    writeln!(out, "key {:016x}", xxh3(&e.page, 0)).unwrap();
    for (j, (no, pg)) in e.value_pages.iter().enumerate() {
        writeln!(out, "value {j:02} page={no:05} {:016x}", xxh3(pg, 0)).unwrap();
    }
    out
}

/// The encoder's bytes equal the frozen files. Green at the red commit:
/// it pins the test's encoder, so the goldens cannot drift with the code.
#[test]
fn goldens_match_the_frozen_files() {
    let bless = std::env::var("GLUON_BLESS").is_ok_and(|v| v == "1");
    for c in &goldens() {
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

/// The cases have the shapes the module doc lists. Green at the red
/// commit (a fixture check).
#[test]
fn golden_cases_have_the_listed_shapes() {
    let gs = goldens();
    let kinds = |g: &Golden| {
        g.spec
            .entries
            .iter()
            .map(|e| e.v.code())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        kinds(&gs[0]),
        vec![0, 2, 1, 2, 0, 2, 2],
        "cb-inline-dict1 kinds"
    );
    assert_eq!(
        kinds(&gs[1]),
        vec![0, 2, 1, 2, 0, 2, 2],
        "cb-inline-nodict kinds"
    );
    assert_eq!(kinds(&gs[2]), vec![4, 5, 5, 2, 5, 0], "cb-run kinds");
    assert_eq!(kinds(&gs[3]), vec![0, 2, 4, 5, 1, 5], "cb-ilv-head0 kinds");
    assert_eq!(kinds(&gs[4]), vec![1, 4, 5, 5], "cb-ilv-back1-lean kinds");
    for g in &gs {
        let s = &g.spec;
        let e = encode(s);
        assert_eq!(e.flags & ALL_PLAIN, 0, "{}: ALL_PLAIN", g.name);
        assert_eq!(s.codec(), 1, "{}: codec", g.name);
        assert_eq!(e.flags & HAS_RUN != 0, s.has_run(), "{}: HAS_RUN", g.name);
        for (i, en) in s.entries.iter().enumerate() {
            let lim = if en.same_key { O } else { C };
            let n = en.v.stored().len();
            match &en.v {
                V::Packed(_) => assert!(
                    (2..=lim).contains(&n),
                    "{}: entry {i}: kind 2 of {n} B",
                    g.name
                ),
                V::PackedRun(_) => assert!(
                    n > lim && n <= 65_535,
                    "{}: entry {i}: kind 5 of {n} B",
                    g.name
                ),
                _ => {}
            }
            if let Some(raw) = &g.raws[i] {
                assert!(
                    n < raw.len(),
                    "{}: entry {i}: stored {n} not under raw",
                    g.name
                );
            }
        }
    }
    // The edges the doc names.
    assert_eq!(
        gs[0].raws[3].as_ref().map(Vec::len),
        Some(65_536),
        "raw 65,536"
    );
    assert_eq!(gs[0].spec.entries[4].v.stored().len(), C, "kind 0 at C");
    assert_eq!(gs[0].spec.entries[6].key, vec![0xFF; 5], "an FF key");
    assert!(gs[2].spec.entries[2].same_key && gs[2].spec.entries[2].v.stored().len() <= C);
    assert!(gs[4].spec.lean && layout(&gs[4].spec).no_vend, "NO_VEND");
    assert_eq!(
        (gs[4].spec.page_no - gs[4].spec.base, gs[4].spec.head),
        (1, 1000)
    );
    assert_eq!(gs[1].spec.aux(), 0, "no dictionary: aux 0");
    assert_ne!(gs[0].spec.aux(), 0, "slot 1: aux is the id's low 32 bits");
}

/// The test dictionary's id is the adapter's (`TableEncDict::id`), and its
/// decoder bytes are the bytes (green: CA's adapter).
#[test]
fn the_test_dictionary_is_the_adapters() {
    let d = dict_bytes();
    let t = gluon_storage::compress::TableEncDict::from_bytes(&d).expect("dictionary");
    assert_eq!(t.as_bytes(), d.as_slice(), "decoder bytes");
    assert_eq!(t.id(), dict_id_of(&d), "dict_id");
}

// ───────────────────────────── parsers ─────────────────────────────

/// C4: every golden is accepted by every parser at every level.
#[test]
fn goldens_are_accepted_by_both_parsers_at_every_level() {
    for g in goldens() {
        let e = encode(&g.spec);
        accept(&e.page, g.spec.page_no, &g.ctx(), g.name);
    }
}

/// The entries of `s`, as a parser must return them: a packed inline value
/// is a `ValueLoc::Inline` of its stored bytes, a packed out-of-line one a
/// `ValueLoc::Run` of `rend[i-1]..rend[i]`.
fn check_entries(what: &str, s: &PageSpec, page: &PageBuf, got: &[PageEntry]) {
    assert_eq!(got.len(), s.entries.len(), "{what}: entry count");
    let mut rend = 0usize;
    for (i, (g, w)) in got.iter().zip(&s.entries).enumerate() {
        let before = rend;
        rend += w.v.run_bytes().len();
        assert_eq!(g.key, w.key, "{what}: entry {i}: key");
        assert_eq!(g.seq, w.seq, "{what}: entry {i}: seq");
        assert_eq!(g.kind, w.v.kind(), "{what}: entry {i}: kind");
        assert_eq!(g.same_key, w.same_key, "{what}: entry {i}: same_key");
        match (&w.v, g.value) {
            (V::Tomb, ValueLoc::None) => {}
            (V::Inline(v) | V::Packed(v), ValueLoc::Inline { start, end }) => {
                assert_eq!(
                    &page[start..end],
                    v.as_slice(),
                    "{what}: entry {i}: heap bytes"
                );
            }
            (V::Run(v) | V::PackedRun(v), ValueLoc::Run { start, end }) => {
                assert_eq!(
                    (start as usize, end as usize),
                    (before, before + v.len()),
                    "{what}: entry {i}: ValueLoc::Run is not rend[i-1]..rend[i]"
                );
            }
            (w, g) => panic!("{what}: entry {i}: {g:?} for {w:?}"),
        }
    }
}

/// C4: both parsers, at every level, and the trusted view read every
/// golden back: entries, flags (`ALL_PLAIN` clear), `codec()`, `dict()`.
#[test]
fn goldens_read_back_by_both_parsers() {
    for g in goldens() {
        let s = &g.spec;
        let e = encode(s);
        let cx = g.ctx();
        let p = s.page_no;
        let kp = parse_key_page(&e.page, p, &cx)
            .unwrap_or_else(|err| panic!("{}: parse_key_page: {err}", g.name));
        let w = format!("{}: parse_key_page", g.name);
        assert_eq!(kp.flags(), e.flags, "{w}: flags");
        assert_eq!(
            kp.flags() & ALL_PLAIN,
            0,
            "{w}: ALL_PLAIN on a page of packed values"
        );
        assert_eq!(kp.codec(), 1, "{w}: codec()");
        assert_eq!(kp.dict(), s.dict, "{w}: dict()");
        assert_eq!(kp.run_pages() as usize, e.offs.run_pages, "{w}: run_pages");
        assert_eq!(kp.run_len() as usize, s.run_len(), "{w}: run_len");
        check_entries(&w, s, &e.page, kp.entries());
        for k in levels() {
            for trusted in [false, true] {
                let v = if trusted {
                    KeyPageView::trusted(&e.page, p, k)
                } else {
                    KeyPageView::parse_with_kernels(&e.page, p, &cx, k).unwrap_or_else(|err| {
                        panic!("{}: KeyPageView at {}: {err}", g.name, k.level())
                    })
                };
                let w = format!("{}: view (trusted {trusted}) at {}", g.name, k.level());
                assert_eq!(v.flags(), e.flags, "{w}: flags");
                assert_eq!(v.codec(), 1, "{w}: codec()");
                assert_eq!(v.dict(), s.dict, "{w}: dict()");
                let got: Vec<PageEntry> = (0..v.len()).map(|i| v.entry(i)).collect();
                check_entries(&w, s, &e.page, &got);
                assert_eq!(
                    got,
                    kp.entries(),
                    "{w}: entries differ from parse_key_page's"
                );
            }
        }
    }
}

/// C4 with CA: each packed entry's stored bytes, located by the parser,
/// decode through `ValueDecoder` with the slot's dictionary (at every
/// level) to the raw value.
#[test]
fn golden_packed_values_decode_to_the_raw_values() {
    for g in goldens() {
        let s = &g.spec;
        let e = encode(s);
        let kp = parse_key_page(&e.page, s.page_no, &g.ctx())
            .unwrap_or_else(|err| panic!("{}: parse_key_page: {err}", g.name));
        for k in levels() {
            let mut d = ValueDecoder::with_level(&g.table_dict(), k.level())
                .unwrap_or_else(|err| panic!("{}: decoder: {err}", g.name));
            for (i, en) in kp.entries().iter().enumerate() {
                let Some(raw) = &g.raws[i] else { continue };
                let stored = stored_of(&e.page, &en.value, s, &e.value_pages);
                assert_eq!(
                    stored,
                    s.entries[i].v.stored(),
                    "{}: entry {i}: stored",
                    g.name
                );
                let mut out = Vec::new();
                d.unpack_into(&stored, &mut out)
                    .unwrap_or_else(|err| panic!("{}: entry {i} at {}: {err}", g.name, k.level()));
                assert!(
                    out == *raw,
                    "{}: entry {i} at {}: decoded bytes",
                    g.name,
                    k.level()
                );
            }
        }
    }
}

// ───────────────────────────── the builder hook ─────────────────────────────

fn config(s: &PageSpec) -> BuilderConfig {
    BuilderConfig {
        inline_max: C,
        old_inline_max: O,
        lean_pages: s.lean,
        value_layout: if s.ilv {
            ValueLayout::Interleaved { max_back: 4 }
        } else {
            ValueLayout::Runs
        },
        ..BuilderConfig::default()
    }
}

/// `s` through the builder: `set_dict` (when `packed`), then each entry by
/// `add` or (packed) `add_packed`. Returns the region's pages.
fn build(s: &PageSpec, packed: bool) -> Vec<PageBuf> {
    let mut b = GroupBuilder::new(config(s), ID).expect("GroupBuilder::new");
    if packed {
        b.set_dict(s.dict, s.dict_id).expect("set_dict");
    }
    for (i, e) in s.entries.iter().enumerate() {
        let r = match &e.v {
            V::Tomb => b.add(&e.key, e.seq, Kind::Tombstone, &[]),
            V::Inline(v) | V::Run(v) => b.add(&e.key, e.seq, Kind::Value, v),
            V::Packed(v) | V::PackedRun(v) => b.add_packed(&e.key, e.seq, v),
            V::Large { .. } => panic!("fixture: no large value in a parity case"),
        };
        r.unwrap_or_else(|err| panic!("entry {i}: {err}"));
    }
    b.finish().expect("finish").pages
}

/// The encoder's pages of `s`: the key page at `p` = 0, then its value
/// pages.
fn want_pages(s: &PageSpec) -> Vec<PageBuf> {
    let e = encode(s);
    let mut v = vec![e.page];
    v.extend(e.value_pages.iter().map(|(_, p)| *p));
    v
}

/// `s` with each packed value stored plain: the same bytes, kind 0 for a
/// kind 2 entry and kind 4 for a kind 5 one (the builder classes a raw
/// value by its length as the hook places a packed one by its stored
/// length), no dictionary.
fn plain_twin(s: &PageSpec) -> PageSpec {
    let mut t = s.clone();
    for e in &mut t.entries {
        e.v = match &e.v {
            V::Packed(v) => V::Inline(v.clone()),
            V::PackedRun(v) => V::Run(v.clone()),
            other => other.clone(),
        };
    }
    t.dict = 0;
    t.dict_id = 0;
    t
}

fn page0_cases() -> Vec<Golden> {
    goldens()
        .into_iter()
        .filter(|g| g.spec.page_no == 0)
        .collect()
}

/// Green at the red commit: the parity harness reproduces the encoder's
/// bytes on each page-0 case's codec-0 twin, so the encoder and the
/// builder agree on everything but the packed kinds.
#[test]
fn parity_harness_matches_the_encoder_on_codec_0_twins() {
    for g in page0_cases() {
        let t = plain_twin(&g.spec);
        let got = build(&t, false);
        let want = want_pages(&t);
        assert_eq!(got.len(), want.len(), "{} twin: pages", g.name);
        for (p, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                a == b,
                "{} twin: page {p} differs from the encoder's",
                g.name
            );
        }
    }
}

/// C4: the builder's hook (`set_dict`, `add_packed`) writes each page-0
/// golden's key page and value pages byte for byte.
#[test]
fn the_builder_hook_writes_the_golden_pages() {
    for g in page0_cases() {
        let got = build(&g.spec, true);
        let want = want_pages(&g.spec);
        assert_eq!(got.len(), want.len(), "{}: pages", g.name);
        for (p, (a, b)) in got.iter().zip(&want).enumerate() {
            if a != b {
                let at = a.iter().zip(b).position(|(x, y)| x != y).unwrap();
                panic!("{}: page {p} differs at byte {at:#05x}", g.name);
            }
        }
    }
}

/// The kinds byte of lane `i` of a key page.
fn lane_kind(page: &PageBuf, i: usize) -> u8 {
    page[0x80 + 128 * (i / 16) + 0x70 + i % 16]
}

/// C4 (§3.1, F5, F8): `add_packed` places by stored length: kind 2 for
/// `2..=lim`, kind 5 above (to 65,535), `lim` = `C` or, for an older
/// version, `O`; and rejects 0, 1 and 65,536 bytes, leaving the builder
/// unchanged.
#[test]
fn add_packed_places_by_stored_length() {
    for (c, o) in [(512usize, 0usize), (512, 512), (2048, 100), (0, 0)] {
        let cfg = BuilderConfig {
            inline_max: c,
            old_inline_max: o,
            ..BuilderConfig::default()
        };
        let what = format!("(C, O) = ({c}, {o})");
        let mut b = GroupBuilder::new(cfg, ID).expect("new");
        b.set_dict(0, 0).expect("set_dict(0, 0)");
        let mut g = Mix(0xCB_0010);
        // (key, seq, stored length, expected code)
        let mut rows: Vec<(Vec<u8>, u64, usize, u8)> = Vec::new();
        for (k, len) in [2usize, 3, c.max(2), (c + 1).max(2), 2049, 65_535]
            .into_iter()
            .enumerate()
        {
            let code = if len <= c { 2 } else { 5 };
            rows.push((format!("cb/p/{k:04}").into_bytes(), 1000, len, code));
        }
        // Older versions of the last key, classed by `O`.
        for (seq, len) in [(999u64, 2usize), (998, o.max(2)), (997, (o + 1).max(2))] {
            let code = if len <= o { 2 } else { 5 };
            rows.push((rows.last().unwrap().0.clone(), seq, len, code));
        }
        let mut accepted = Vec::new();
        for (key, seq, len, code) in &rows {
            // A rejected call in front of each accepted one: the builder is
            // unchanged by it.
            for bad in [0usize, 1, 65_536] {
                let r = b.add_packed(key, *seq, &g.bytes(bad));
                assert!(
                    matches!(r, Err(Error::InvalidArgument(_))),
                    "{what}: add_packed of {bad} B: {r:?}"
                );
            }
            b.add_packed(key, *seq, &g.bytes(*len))
                .unwrap_or_else(|e| panic!("{what}: add_packed of {len} B: {e}"));
            accepted.push(*code);
        }
        let region = b.finish().expect("finish");
        // Read the kinds back from every key page in order.
        let mut codes = Vec::new();
        for r in &region.refs {
            let pg = &region.pages[r.page as usize];
            let n = le16(pg, 0x04) as usize;
            for i in 0..n {
                codes.push(lane_kind(pg, i) & 7);
            }
            assert_eq!(pg[T_CODEC], 1, "{what}: page {}: codec", r.page);
            assert_eq!(
                (le16(pg, T_DICT), le32(pg, H_AUX)),
                (0, 0),
                "{what}: dict, aux"
            );
        }
        assert_eq!(codes, accepted, "{what}: kinds by stored length");
    }
}

/// C4 (F2, F4): a table's key pages that hold a packed value get codec 1,
/// the slot and `aux`; those that hold none keep codec, `dict` and `aux`
/// 0. Every page is accepted under the table's codec context.
#[test]
fn only_pages_with_packed_values_carry_the_codec() {
    let d = dict_bytes();
    let id = dict_id_of(&d);
    let mut b = GroupBuilder::new(
        BuilderConfig {
            inline_max: C,
            old_inline_max: O,
            ..BuilderConfig::default()
        },
        ID,
    )
    .expect("new");
    b.set_dict(1, id).expect("set_dict");
    let mut g = Mix(0xCB_0011);
    let mut want_packed_keys = std::collections::BTreeSet::new();
    for i in 0..400u32 {
        let key = format!("cb/m/{i:05}").into_bytes();
        if (150..170).contains(&i) {
            let mut raw = text(&mut g, 80);
            raw.extend(repetitive(700));
            b.add_packed(&key, 7, &pack(&raw, Some(&d)))
                .expect("add_packed");
            want_packed_keys.insert(key);
        } else {
            b.add(&key, 7, Kind::Value, &g.bytes(90)).expect("add");
        }
    }
    let region = b.finish().expect("finish");
    assert!(region.refs.len() >= 4, "fixture: several key pages");
    let cx = ctx(false, region.group_pages, C, O, codec_one(id));
    let mut seen = 0;
    for r in &region.refs {
        let pg = &region.pages[r.page as usize];
        let kp =
            parse_key_page(pg, r.page, &cx).unwrap_or_else(|e| panic!("key page {}: {e}", r.page));
        let has = kp
            .entries()
            .iter()
            .any(|e| want_packed_keys.contains(&e.key));
        seen += kp
            .entries()
            .iter()
            .filter(|e| e.kind == ValueKind::PackedValue)
            .count();
        let want = if has { (1, 1, id as u32) } else { (0, 0, 0) };
        assert_eq!(
            (pg[T_CODEC], le16(pg, T_DICT), le32(pg, H_AUX)),
            want,
            "key page {}: codec, dict, aux",
            r.page
        );
        accept(pg, r.page, &cx, &format!("key page {}", r.page));
    }
    assert_eq!(seen, 20, "every packed value is a kind 2 entry");
}

/// C4: `set_dict` only before the first entry, a slot in `0..=8`, and no
/// id with slot 0.
#[test]
fn set_dict_rules() {
    let mk = || GroupBuilder::new(BuilderConfig::default(), ID).expect("new");
    let mut b = mk();
    b.add(b"a", 1, Kind::Value, b"x").expect("add");
    assert!(
        matches!(b.set_dict(1, 5), Err(Error::InvalidArgument(_))),
        "after add"
    );
    for (slot, id, ok) in [
        (0u16, 0u64, true),
        (1, 7, true),
        (8, u64::MAX, true),
        (9, 7, false),
        (0, 7, false),
    ] {
        let r = mk().set_dict(slot, id);
        assert_eq!(r.is_ok(), ok, "set_dict({slot}, {id}): {r:?}");
        if let Err(e) = r {
            assert!(
                matches!(e, Error::InvalidArgument(_)),
                "set_dict({slot}, {id}): {e:?}"
            );
        }
    }
}
