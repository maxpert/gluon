//! Slice 034 (G1), acceptance 4: hostile pages (design 04 §1.8, §1.9).
//!
//! Every §1.9 hostile case that concerns a page, the canonical-form ones
//! included, each breaking one rule with every checksum and hash recomputed
//! (unless the hash is what the case tests). Each must give
//! `Error::Corruption`, never a panic, and parsing any key page of a case
//! must allocate at most [`PARSE_ALLOC_MAX`] bytes (bounded memory; a
//! counting allocator below measures it per thread). The cases are read
//! through the walk of `g1_util/walk.rs` (open, scan, every group through
//! its ref, gets), whose page-level steps are all G1's.
//!
//! Ported from the lab's `groups_hostile.rs` and `groups_review.rs`, plus
//! the §1.9 cases the lab had none for: a non-zero `kinds` byte in an
//! unused lane, a `check` computed over the padded directory page, the
//! remaining section offsets, the header's flags one by one, and a wrong
//! object identity.
//!
//! Not here (G3's, per the slice): the footer cases and the index level 0
//! cases (overlapping children, a last child short of `group_pages`, 1- and
//! 3-byte level 0 values). The lab stand-ins for those (`TableMeta`,
//! `GroupRef`) are judged in `gluon-lab/tests/g1_parity.rs`.
//!
//! Bounded time is not measured: tests use no wall clock. Every loop in the
//! parser is bounded by `n ≤ 256`, `run_pages ≤ 64` and the page size; the
//! fuzz below would hang on an unbounded loop.
//!
//! `GLUON_G1_FUZZ` sets the fuzz cases per seed (default 300); seeds as in
//! `g1_util::seeds` (default 2).

mod fmta_util;
mod g1_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

use g1_util::named;
use g1_util::*;

// ───────────────────────────── counting allocator ─────────────────────────────

/// Most bytes one `parse_key_page` call may allocate, whatever the page: 256
/// keys of at most 1,024 bytes, plus the entry list.
const PARSE_ALLOC_MAX: u64 = 1 << 20;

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

// ───────────────────────────── cases ─────────────────────────────

#[derive(Clone)]
struct Case {
    pages: Vec<PageBuf>,
    meta: Meta,
    refs: Vec<GroupRef>,
}

impl Case {
    fn of(r: &GroupRegion, c: &BuilderConfig) -> Case {
        Case {
            pages: r.pages.clone(),
            meta: meta_of(r, c, ID),
            refs: r.refs.clone(),
        }
    }

    fn read(&self) -> Result<(), Error> {
        read_all(&self.pages, self.meta, &self.refs)
    }

    fn seed(&self) -> u64 {
        seed_of(&self.meta.identity)
    }

    /// Applies `f` to key page `p` and re-seals its checksum.
    fn patch_key(&mut self, p: usize, f: impl FnOnce(&mut PageBuf, &Hdr)) -> &mut Case {
        let seed = self.seed();
        let b = &mut self.pages[p];
        let h = hdr(b);
        f(b, &h);
        reseal(b, seed);
        self
    }

    /// Recomputes `rhash` of the key page at `p` from its run pages and
    /// re-seals it.
    fn rehash(&mut self, p: usize) -> &mut Case {
        let h = hdr(&self.pages[p]);
        let hashes: Vec<u64> = (0..h.run_pages.min(64))
            .filter_map(|j| self.pages.get(p + 1 + j).map(|x| run_hash(x)))
            .collect();
        self.patch_key(p, |b, h| {
            for (j, x) in hashes.iter().enumerate() {
                if h.rhash_off + 8 * j + 8 <= PAYLOAD_END {
                    put64(b, h.rhash_off + 8 * j, *x);
                }
            }
        })
    }

    /// Parses every page that claims to be a key page (layout 0x02,
    /// `page_type` 1) on its own, counting allocations: each call must stay
    /// within `PARSE_ALLOC_MAX` and must not panic.
    fn check_parse_bounded(&self, what: &str) {
        let ctx = self.meta.context();
        for (p, b) in self.pages.iter().enumerate() {
            if b[0] != 0x02 || b[0xFF4] != PAGE_TYPE_DATA {
                continue;
            }
            let before = allocated();
            let got = catch_unwind(AssertUnwindSafe(|| {
                parse_key_page(b, p as u32, &ctx).map(|_| ())
            }));
            let used = allocated() - before;
            if let Err(e) = got {
                panic!(
                    "fixed case \"{what}\": parse_key_page({p}) panicked: {}",
                    panic_text(e.as_ref())
                );
            }
            assert!(
                used <= PARSE_ALLOC_MAX,
                "fixed case \"{what}\": parse_key_page({p}) allocated {used} bytes"
            );
        }
    }

    #[track_caller]
    fn expect_corrupt(&self, what: &str) {
        self.check_parse_bounded(what);
        let got = catch_unwind(AssertUnwindSafe(|| self.read()));
        match got {
            Err(e) => panic!(
                "fixed case \"{what}\": the walk panicked: {}",
                panic_text(e.as_ref())
            ),
            Ok(Ok(())) => panic!("fixed case \"{what}\": accepted"),
            // Slice FMT-A: a case that sets an unknown layout, codec or flag
            // is a newer build's page, not a corrupt one. Only the group
            // region holds key pages.
            Ok(Err(e)) => {
                let (id, seed) = (self.meta.identity.object_id, self.seed());
                let newer = (0..)
                    .zip(self.pages.iter().take(self.meta.group_pages as usize))
                    .any(|(p, b)| fmta_util::newer_page(b, p, id, seed, PAGE_TYPE_DATA));
                fmta_util::check_refusal(&e, newer, &format!("fixed case \"{what}\""));
            }
        }
    }
}

#[track_caller]
fn control(c: &Case, what: &str) {
    let got = c.read();
    assert!(
        got.is_ok(),
        "fixed control \"{what}\": the unmodified region must read, got {got:?}"
    );
}

fn t_mix() -> Case {
    let (_, c, r) = named::t_mix();
    Case::of(&r, &c)
}

fn t_inline() -> Case {
    let mut rng = SimRng::new(2);
    let mut m = Model::default();
    for k in [b"a", b"b", b"c", b"d", b"e"] {
        m.put(k, 5, Kind::Value, &value_bytes(&mut rng, 100));
    }
    let c = cfg_co(1024, 0);
    Case::of(&build(&m, &c, "t_inline"), &c)
}

/// "a" inline 10 B, "b" large 65,537 B: large region of 18 pages.
fn t_large() -> Case {
    let mut rng = SimRng::new(3);
    let mut m = Model::default();
    m.put(b"a", 5, Kind::Value, &value_bytes(&mut rng, 10));
    m.put(b"b", 6, Kind::Value, &value_bytes(&mut rng, 65_537));
    let c = cfg_co(1024, 0);
    let r = build(&m, &c, "t_large");
    assert_eq!(r.large_pages, 18, "t_large: large_pages");
    Case::of(&r, &c)
}

/// 33 values of 8,000 B: group 0 at 0 with 63 run pages, group 1 at 64.
fn t_two() -> Case {
    let m = lens_model(&[8000; 33], 4);
    let c = cfg_co(1024, 0);
    let r = build(&m, &c, "t_two");
    assert_eq!(
        key_page_numbers(&r.pages, r.group_pages),
        vec![0, 64],
        "t_two: key pages"
    );
    Case::of(&r, &c)
}

fn t_prefix() -> Case {
    let mut m = Model::default();
    for k in ["prefix/a1", "prefix/a2", "prefix/b3"] {
        m.put(k.as_bytes(), 1, Kind::Value, b"value");
    }
    let c = cfg_co(1024, 0);
    let r = build(&m, &c, "t_prefix");
    assert_eq!(hdr(&r.pages[0]).cp, 7, "t_prefix: cp_len");
    Case::of(&r, &c)
}

// ───────────────────────────── run_pages and HAS_RUN ─────────────────────────────

#[test]
fn run_pages_out_of_range_or_disagreeing_with_rend() {
    let base = t_mix();
    control(&base, "t_mix");
    for (v, what) in [
        (65u16, "run_pages = 65"),
        (3, "run_pages one more than ceil(rend[n-1] / 4096)"),
        (1, "run_pages one less"),
        (0, "run_pages 0 with HAS_RUN"),
        (u16::MAX, "run_pages = 65,535"),
    ] {
        let mut c = base.clone();
        c.patch_key(0, |b, _| put16(b, 0x16, v));
        c.expect_corrupt(what);
    }
}

#[test]
fn has_run_must_match_kind_4() {
    let mut c = t_mix();
    c.patch_key(0, |b, h| put16(b, 0x02, h.flags & !HAS_RUN));
    c.expect_corrupt("HAS_RUN clear with a kind 4");
    let base = t_inline();
    control(&base, "t_inline");
    let mut c = base.clone();
    c.patch_key(0, |b, h| put16(b, 0x02, h.flags | HAS_RUN));
    c.expect_corrupt("HAS_RUN set with no kind 4");
}

#[test]
fn flags_must_agree_with_the_entries() {
    for bit in 7..16 {
        let mut c = t_mix();
        c.patch_key(0, |b, h| put16(b, 0x02, h.flags | (1 << bit)));
        c.expect_corrupt(&format!("unknown flag bit {bit}"));
    }
    for (bit, name) in [
        (UNIQUE_KEYS, "UNIQUE_KEYS"),
        (ALL_PLAIN, "ALL_PLAIN"),
        (HAS_TOMBSTONE, "HAS_TOMBSTONE"),
        (HAS_LARGE, "HAS_LARGE"),
    ] {
        for base in [t_mix(), t_inline(), t_large()] {
            let mut c = base.clone();
            c.patch_key(0, |b, h| put16(b, 0x02, h.flags ^ bit));
            c.expect_corrupt(&format!("{name} toggled"));
        }
    }
}

// ───────────────────────────── rend ─────────────────────────────

#[test]
fn rend_decreasing() {
    let mut c = t_mix();
    c.patch_key(0, |b, h| put32(b, h.rend_off + 4 * 3, 1400));
    c.expect_corrupt("rend decreasing");
}

#[test]
fn rend_step_of_65537() {
    // C = 0: "a" run 2 B, "b" run 65,536 B, rend = [2, 65538]. Moving
    // rend[0] to 1 keeps the run's length and makes b's step 65,537.
    let mut rng = SimRng::new(5);
    let mut m = Model::default();
    m.put(b"a", 1, Kind::Value, &value_bytes(&mut rng, 2));
    m.put(b"b", 2, Kind::Value, &value_bytes(&mut rng, 65_536));
    let co = cfg_co(0, 0);
    let base = Case::of(&build(&m, &co, "rend step"), &co);
    control(&base, "rend step");
    let mut c = base.clone();
    c.patch_key(0, |b, h| {
        assert_eq!(rend(b, h, 0), 2, "test bug: rend[0]");
        put32(b, h.rend_off, 1)
    });
    c.expect_corrupt("rend step of 65,537");
}

#[test]
fn rend_step_on_a_tombstone_or_an_inline_value() {
    let mut c = t_mix();
    c.patch_key(0, |b, h| put32(b, h.rend_off + 4 * 2, 1600));
    c.expect_corrupt("rend step on a Tombstone");
    let mut c = t_mix();
    c.patch_key(0, |b, h| put32(b, h.rend_off, 10));
    c.expect_corrupt("rend step on an inline Value");
}

#[test]
fn rend_last_is_u32_max() {
    let mut c = t_mix();
    c.patch_key(0, |b, h| put32(b, h.rend_off + 4 * (h.n - 1), u32::MAX));
    c.expect_corrupt("rend[n-1] = u32::MAX");
}

// ───────────────────────────── offsets and zeros ─────────────────────────────

#[test]
fn section_offsets_off_by_8() {
    for (base, name) in [(t_mix(), "t_mix"), (t_inline(), "t_inline")] {
        for (field, fname) in [
            (0x0Ausize, "seq_off"),
            (0x0C, "vend_off"),
            (0x0E, "kheap_off"),
            (0x12, "vheap_off"),
            (0x2C, "rend_off"),
            (0x2E, "rhash_off"),
        ] {
            if le16(&base.pages[0], field) == 0 {
                continue;
            }
            for delta in [8i32, -8] {
                let mut c = base.clone();
                c.patch_key(0, |b, _| {
                    let v = le16(b, field) as i32 + delta;
                    put16(b, field, v as u16)
                });
                c.expect_corrupt(&format!("{name}: {fname} {delta:+}"));
            }
        }
    }
    for field in [0x2Cusize, 0x2E] {
        let mut c = t_inline();
        c.patch_key(0, |b, h| put16(b, field, h.kheap_off as u16));
        c.expect_corrupt(&format!("offset {field:#x} non-zero without HAS_RUN"));
    }
}

#[test]
fn non_zero_byte_after_rhash_or_between_sections() {
    let mut c = t_mix();
    c.patch_key(0, |b, h| {
        let at = h.rhash_off + 8 * h.run_pages;
        assert!(at < PAYLOAD_END);
        b[at] = 1;
    });
    c.expect_corrupt("non-zero byte between rhash and 0xFE8");
    let mut c = t_mix();
    c.patch_key(0, |b, _| b[PAYLOAD_END - 1] = 0x80);
    c.expect_corrupt("non-zero byte just before 0xFE8");
    // t_mix: the value heap holds 150 bytes, 2 bytes of padding before rhash.
    let mut c = t_mix();
    c.patch_key(0, |b, h| {
        let at = h.vheap_off + h.vheap_len;
        assert!(at < h.rhash_off, "test bug: no gap before rhash");
        b[at] = 1;
    });
    c.expect_corrupt("non-zero byte between the value heap and rhash");
}

#[test]
fn a_consistent_group_of_65_run_pages_is_rejected_by_the_cap_only() {
    // Control: 4 values of 65,536 bytes, a run of exactly 64 pages.
    let (pages, meta, refs) = two_groups(&[65_536; 4]);
    assert_eq!(meta.group_pages, 66, "control: group_pages");
    let got = read_all(&pages, meta, &refs);
    assert!(got.is_ok(), "control: a 64-page run must read, got {got:?}");
    // One more 2,000-byte value: 65 run pages, rend[n-1] = 264,144, every
    // step in 1..=65,536, rhash and padding right, and the footer rule
    // group_pages <= 65 x key_pages holding (67 <= 130).
    let (pages, meta, refs) = two_groups(&[65_536, 65_536, 65_536, 65_536, 2000]);
    assert_eq!(hdr(&pages[0]).run_pages, 65, "test bug: run_pages");
    assert_eq!(meta.group_pages, 67, "test bug: group_pages");
    let c = Case { pages, meta, refs };
    c.expect_corrupt("a 65-page run");
}

/// Key page 0 with `lens` as run values under `C` = 1,024 (keys "a", "b",
/// ...), then key page "z" with one inline value; encoded by the oracle.
fn two_groups(lens: &[usize]) -> (Vec<PageBuf>, Meta, Vec<GroupRef>) {
    let mut rng = SimRng::new(65);
    let es: Vec<OEntry> = lens
        .iter()
        .enumerate()
        .map(|(i, &len)| OEntry {
            key: vec![b'a' + i as u8],
            seq: 100 + i as u64,
            vk: ValueKind::Run,
            same_key: false,
            value: value_bytes(&mut rng, len),
            large_ref: None,
        })
        .collect();
    let seed = seed_of(&ID);
    let (kp0, run) = encode_key_page(&es, false, 0, ID.object_id, seed);
    let run_pages = run.len().div_ceil(PAGE_SIZE);
    let mut pages = vec![kp0];
    for ch in run.chunks(PAGE_SIZE) {
        let mut pg = [0u8; PAGE_SIZE];
        pg[..ch.len()].copy_from_slice(ch);
        pages.push(pg);
    }
    let p1 = pages.len() as u32;
    let z = vec![OEntry {
        key: b"z".to_vec(),
        seq: 7,
        vk: ValueKind::Inline,
        same_key: false,
        value: b"v".to_vec(),
        large_ref: None,
    }];
    let (kp1, _) = encode_key_page(&z, false, p1, ID.object_id, seed);
    pages.push(kp1);
    let meta = Meta {
        identity: ID,
        cutoffs: cut(1024, 0),
        key_pages: 2,
        group_pages: pages.len() as u32,
        large_pages: 0,
    };
    let last = es.last().unwrap();
    let refs = vec![
        GroupRef {
            page: 0,
            run: run_pages as u8,
            front: hdr(&kp0).vheap_off.div_ceil(64) as u8,
            last_key: last.key.clone(),
            last_seq: last.seq,
        },
        GroupRef {
            page: p1,
            run: 0,
            front: hdr(&kp1).vheap_off.div_ceil(64) as u8,
            last_key: b"z".to_vec(),
            last_seq: 7,
        },
    ];
    (pages, meta, refs)
}

// ───────────────────────────── canonical form (from groups_review.rs) ─────────────────────────────

/// What [`encode`] builds: distinct keys in ascending order with inline
/// values, and overrides for the fields the cases break.
#[derive(Clone)]
struct Spec {
    entries: Vec<(Vec<u8>, Seq, Vec<u8>)>,
    cp: Option<usize>,
    seq_w: Option<usize>,
    seq_base: Option<u64>,
    seq_max: Option<u64>,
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
            seq_max: None,
            kheap_extra: 0,
            vheap_extra: 0,
        }
    }

    fn model(&self) -> Model {
        let mut m = Model::default();
        for (k, s, v) in &self.entries {
            m.put(k, *s, Kind::Value, v);
        }
        m
    }

    fn last(&self) -> (Vec<u8>, Seq) {
        let (k, s, _) = self.entries.last().unwrap();
        (k.clone(), *s)
    }
}

/// Encodes an inline-only key page from `spec` at logical page `page_no`,
/// sealed for `ID`, following §1.3 with the overrides.
fn encode_at(spec: &Spec, page_no: u32) -> PageBuf {
    let es = &spec.entries;
    let n = es.len();
    let cp = spec
        .cp
        .unwrap_or_else(|| common_prefix(&es[0].0, &es[n - 1].0));
    let lo = es.iter().map(|e| e.1).min().unwrap();
    let hi = es.iter().map(|e| e.1).max().unwrap();
    let seq_base = spec.seq_base.unwrap_or(lo);
    let seq_max = spec.seq_max.unwrap_or(hi);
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
    put32(&mut b, 0xFF0, page_no);
    b[0xFF4] = PAGE_TYPE_DATA;
    reseal_id(&mut b);
    b
}

fn encode(spec: &Spec) -> PageBuf {
    encode_at(spec, 0)
}

fn one_page_case(b: &PageBuf, spec: &Spec) -> Case {
    let (last_key, last_seq) = spec.last();
    Case {
        pages: vec![*b],
        meta: Meta {
            identity: ID,
            cutoffs: cut(1024, 0),
            key_pages: 1,
            group_pages: 1,
            large_pages: 0,
        },
        refs: vec![GroupRef {
            page: 0,
            run: 0,
            front: hdr(b).vheap_off.div_ceil(64) as u8,
            last_key,
            last_seq,
        }],
    }
}

/// The natural encoding equals G1's page and reads back; the broken one is
/// refused as [`Case::expect_corrupt`] wants.
#[track_caller]
fn expect_rule(base: &Spec, broken: &PageBuf, rule: &str) {
    let natural = encode(base);
    let co = cfg_co(1024, 0);
    let r = build(&base.model(), &co, rule);
    assert_eq!(
        r.pages.len(),
        1,
        "{rule}: test bug: the base needs one page"
    );
    if let Some(d) = diff_page(&r.pages[0], &natural, true) {
        panic!("{rule}: G1's page differs from the natural encoding: {d}");
    }
    control(&one_page_case(&natural, base), rule);
    one_page_case(broken, base).expect_corrupt(rule);
}

fn abc() -> Spec {
    Spec::three([b"alpha", b"bravo", b"charlie"], [10, 12, 14])
}

#[test]
fn canonical_ilevel_and_aux_are_zero() {
    let mut b = encode(&abc());
    b[0x09] = 1;
    reseal_id(&mut b);
    expect_rule(&abc(), &b, "ilevel 1 on a key page");
    let mut b = encode(&abc());
    put32(&mut b, 0x28, 7);
    reseal_id(&mut b);
    expect_rule(&abc(), &b, "aux 7 on a key page");
}

#[test]
fn canonical_seq_w_is_the_minimal_width() {
    for w in [2usize, 4, 8] {
        let mut s = abc();
        s.seq_w = Some(w);
        expect_rule(
            &abc(),
            &encode(&s),
            &format!("seq_w {w} where 1 holds the span"),
        );
    }
    let mut b = encode(&abc());
    b[0x08] = 3;
    reseal_id(&mut b);
    expect_rule(&abc(), &b, "seq_w 3");
}

#[test]
fn canonical_head_bytes_past_the_valid_count_are_zero() {
    let base = Spec::three([b"k1", b"k2", b"k3"], [10, 12, 14]);
    let mut b = encode(&base);
    let stored = ((u32::from_be_bytes([b'1', 0x01, 0, 0]) ^ 0x8000_0000) as i32).to_le_bytes();
    b[0x80..0x84].copy_from_slice(&stored);
    reseal_id(&mut b);
    expect_rule(&base, &b, "head byte 1 non-zero with 1 valid head byte");
}

#[test]
fn canonical_short_head_has_no_suffix() {
    let base = Spec::three([b"k1111111", b"k2222222", b"k3333333"], [10, 12, 14]);
    let mut b = encode(&base);
    let go = 0x80;
    let stored = ((u32::from_be_bytes([b'2', b'2', b'2', 0]) ^ 0x8000_0000) as i32).to_le_bytes();
    b[go + 4..go + 8].copy_from_slice(&stored);
    b[go + 0x70 + 1] = 1 << 3;
    b[go + 0x40 + 1] = tag(key_hash(b"k222222"));
    reseal_id(&mut b);
    expect_rule(&base, &b, "3 valid head bytes and a suffix");
}

#[test]
fn canonical_head_count_field_and_kinds_bit_6() {
    for hc in [5u8, 6, 7] {
        let mut b = encode(&abc());
        let at = kinds_at(1);
        b[at] = (b[at] & !0x38) | (hc << 3);
        reseal_id(&mut b);
        expect_rule(&abc(), &b, &format!("head-count field {hc}"));
    }
    let mut b = encode(&abc());
    b[kinds_at(1)] |= 0x40;
    reseal_id(&mut b);
    expect_rule(&abc(), &b, "kinds bit 6");
}

#[test]
fn canonical_tag_matches_the_key() {
    let mut b = encode(&abc());
    b[0x80 + 0x40 + 1] ^= 0x01;
    reseal_id(&mut b);
    expect_rule(&abc(), &b, "tag of entry 1 off by one bit");
}

#[test]
fn canonical_heaps_fully_claimed() {
    let base = Spec::three([b"alpha-key", b"bravo-key", b"charlie-key"], [10, 12, 14]);
    let mut s = base.clone();
    s.kheap_extra = 1;
    expect_rule(&base, &encode(&s), "one unclaimed key-heap byte");
    let mut s = abc();
    s.vheap_extra = 1;
    expect_rule(&abc(), &encode(&s), "one unclaimed value-heap byte");
}

#[test]
fn canonical_seq_base_and_max_are_entry_seqs() {
    let mut s = abc();
    s.seq_base = Some(9);
    expect_rule(&abc(), &encode(&s), "seq_base below every seq");
    let mut s = abc();
    s.seq_max = Some(15);
    expect_rule(&abc(), &encode(&s), "seq_max above every seq");
    // Seqs MAX_SEQ - 2 ..= MAX_SEQ, then seq_base and seq_max moved up by
    // one: the same deltas, a page whose last seq is MAX_SEQ + 1.
    let top = Spec::three(
        [b"alpha", b"bravo", b"charlie"],
        [MAX_SEQ - 2, MAX_SEQ - 1, MAX_SEQ],
    );
    let mut b = encode(&top);
    put64(&mut b, 0x18, MAX_SEQ - 1);
    put64(&mut b, 0x20, MAX_SEQ + 1);
    reseal_id(&mut b);
    expect_rule(&top, &b, "seq_max above MAX_SEQ");
    let mut b = encode(&abc());
    put64(&mut b, 0x18, u64::MAX - 1);
    reseal_id(&mut b);
    expect_rule(&abc(), &b, "seq_base near u64::MAX");
}

#[test]
fn canonical_cp_len_is_exact() {
    let base = Spec::three([b"pa1", b"pa2", b"pa3"], [10, 12, 14]);
    for cp in [1usize, 0] {
        let mut s = base.clone();
        s.cp = Some(cp);
        expect_rule(
            &base,
            &encode(&s),
            &format!("cp_len {cp} where the keys share 2"),
        );
    }
    // cp_len above kheap_len, and above kend[0] but within kheap_len.
    let mut b = encode(&base);
    put16(&mut b, 0x06, 3);
    reseal_id(&mut b);
    expect_rule(&base, &b, "cp_len above kheap_len");
    let long = Spec::three([b"alpha-key", b"bravo-key", b"charlie-key"], [10, 12, 14]);
    let mut b = encode(&long);
    assert_eq!(le16(&b, 0x80 + 0x50), 5, "test bug: kend[0]");
    put16(&mut b, 0x06, 6);
    reseal_id(&mut b);
    expect_rule(&long, &b, "cp_len above kend[0]");
    let mut b = encode(&base);
    put16(&mut b, 0x06, 1025);
    reseal_id(&mut b);
    expect_rule(&base, &b, "cp_len 1,025");
}

#[test]
fn canonical_unused_lanes_and_hints() {
    // n = 3: lanes 3..16 of group 0 are padding.
    let base = abc();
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
        let mut b = encode(&base);
        b[at] = v;
        reseal_id(&mut b);
        expect_rule(&base, &b, what);
    }
}

#[test]
fn header_basics() {
    let base = abc();
    for (at, v, what) in [
        (0x00usize, 0x01u8, "layout 0x01"),
        (0x00, 0x03, "layout 0x03"),
        (0x01, 0x01, "kind 1 (index) on a key page"),
        (0x01, 0x02, "kind 2"),
        (0x04, 0x00, "n = 0 (low byte)"),
    ] {
        let mut b = encode(&base);
        b[at] = v;
        if at == 0x04 {
            b[0x05] = 0;
        }
        reseal_id(&mut b);
        expect_rule(&base, &b, what);
    }
    let mut b = encode(&base);
    put16(&mut b, 0x04, 257);
    reseal_id(&mut b);
    expect_rule(&base, &b, "n = 257");
    let mut b = encode(&base);
    put16(&mut b, 0x04, u16::MAX);
    reseal_id(&mut b);
    expect_rule(&base, &b, "n = 65,535");
}

// ───────────────────────────── kinds agree with lengths ─────────────────────────────

/// Builds `m` at `(bc, bo)` and reads it as if built at `(rc, ro)`.
fn reread(m: &Model, (bc, bo): (usize, usize), (rc, ro): (usize, usize), what: &str) {
    let co = cfg_co(bc, bo);
    let base = Case::of(&build(m, &co, what), &co);
    control(&base, what);
    let mut c = base.clone();
    c.meta.cutoffs = cut(rc, ro);
    c.expect_corrupt(what);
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
            &format!("an inline value of C + 1 = {} bytes", cc + 1),
        );
        let mut m = Model::default();
        m.put(b"k", 1, Kind::Value, &value_bytes(&mut rng, cc));
        reread(
            &m,
            (cc - 1, 0),
            (cc, 0),
            &format!("a RunValue of C = {cc} bytes with SAME_KEY clear"),
        );
    }
    let mut m = Model::default();
    m.put(b"k", 2, Kind::Value, &value_bytes(&mut rng, 10));
    m.put(b"k", 1, Kind::Value, &value_bytes(&mut rng, 10));
    reread(
        &m,
        (100, 100),
        (100, 0),
        "an inline non-empty value with SAME_KEY set and O = 0",
    );
    reread(
        &m,
        (100, 0),
        (100, 100),
        "a RunValue of 10 bytes with SAME_KEY set and O = 100",
    );
}

#[test]
fn kind_codes_2_5_6_7() {
    for code in [2u8, 5, 6, 7] {
        for entry in [0usize, 1, 2] {
            let mut c = t_mix();
            c.patch_key(0, |b, _| {
                let at = kinds_at(entry);
                b[at] = (b[at] & !0x07) | code
            });
            c.expect_corrupt(&format!("kind code {code} on entry {entry}"));
        }
    }
}

// ───────────────────────────── large references and directories ─────────────────────────────

#[test]
fn large_slot_of_15_bytes() {
    let base = t_large();
    control(&base, "t_large");
    let mut c = base.clone();
    c.patch_key(0, |b, h| {
        assert_eq!(vend(b, h, 0), 10, "test bug: vend[0]");
        put16(b, h.vend_off, 11)
    });
    c.expect_corrupt("a 15-byte large slot");
}

#[test]
fn large_reference_fields() {
    let base = t_large();
    let slot = |b: &[u8], h: &Hdr| h.vheap_off + vend(b, h, 0);
    for (len, what) in [
        (65_536u32, "large len 65,536"),
        (1, "large len 1"),
        (67_108_865, "large len 64 MiB + 1"),
        (u32::MAX, "large len u32::MAX"),
    ] {
        let mut c = base.clone();
        c.patch_key(0, |b, h| {
            let at = slot(&b[..], h);
            put32(b, at + 4, len)
        });
        c.expect_corrupt(what);
    }
    for (first, what) in [
        (1u32, "extent ends past large_pages"),
        (18, "first_page = large_pages"),
        (u32::MAX, "first_page = u32::MAX"),
    ] {
        let mut c = base.clone();
        c.patch_key(0, |b, h| {
            let at = slot(&b[..], h);
            put32(b, at, first)
        });
        c.expect_corrupt(what);
    }
    let mut c = base.clone();
    c.patch_key(0, |b, h| {
        let at = slot(&b[..], h) + 8;
        b[at] ^= 1
    });
    c.expect_corrupt("large check off by one bit");
}

#[test]
fn large_directory_and_segments() {
    let base = t_large();
    let dir = base.meta.group_pages as usize;
    for (page, at) in [(dir + 1, 0usize), (dir + 17, 1), (dir + 17, 4095)] {
        let mut c = base.clone();
        c.pages[page][at] ^= 0x10;
        c.expect_corrupt(&format!("segment page {page} byte {at}"));
    }
    let mut c = base.clone();
    c.pages[dir][0xFF4] = 1;
    reseal_id(&mut c.pages[dir]);
    c.expect_corrupt("directory page_type 1");
    let mut c = base.clone();
    put32(&mut c.pages[dir], 0xFF0, 0);
    reseal_id(&mut c.pages[dir]);
    c.expect_corrupt("directory page_no wrong");
    let mut c = base.clone();
    c.pages[dir][0] ^= 1;
    reseal_id(&mut c.pages[dir]);
    c.expect_corrupt("directory entry changed");
    // §1.9: a large directory with a non-zero unused entry.
    let mut c = base.clone();
    c.pages[dir][8 * 2] = 1;
    reseal_id(&mut c.pages[dir]);
    c.expect_corrupt("directory: non-zero unused entry");
    let mut c = base.clone();
    c.pages[dir][PAYLOAD_END - 1] = 1;
    reseal_id(&mut c.pages[dir]);
    c.expect_corrupt("directory: non-zero last payload byte");
}

#[test]
fn large_check_over_the_padded_directory_page_is_wrong() {
    // §1.9: `check` computed over the padded directory page (its 4,072-byte
    // payload) instead of the serialised entries.
    let base = t_large();
    let dir = base.meta.group_pages as usize;
    let wrong = xxh3(&base.pages[dir][..PAYLOAD_END], SEED_FILE);
    let mut c = base.clone();
    c.patch_key(0, |b, h| {
        let at = h.vheap_off + vend(b, h, 0) + 8;
        put64(b, at, wrong)
    });
    c.expect_corrupt("check over the padded directory page");
}

#[test]
fn large_segment_padding_is_zero_even_with_matching_hashes() {
    // One 70,000-byte value: a directory page, then segment 0 (16 pages) and
    // segment 1 (4,464 bytes in 2 pages, 3,728 bytes of padding).
    let mut rng = SimRng::new(70);
    let mut m = Model::default();
    m.put(b"big", 9, Kind::Value, &value_bytes(&mut rng, 70_000));
    let co = cfg_co(1024, 0);
    let base = Case::of(&build(&m, &co, "one large value"), &co);
    assert_eq!(base.meta.large_pages, 19, "test bug: large pages");
    control(&base, "one large value");
    let mut c = base.clone();
    let dir = c.meta.group_pages as usize;
    c.pages[dir + 18][4095] = 0x5A;
    let mut padded = Vec::new();
    for page in &c.pages[dir + 17..=dir + 18] {
        padded.extend_from_slice(page);
    }
    put64(&mut c.pages[dir], 8, xxh3(&padded, SEED_FILE));
    let check = xxh3(&c.pages[dir][..16], SEED_FILE);
    reseal_id(&mut c.pages[dir]);
    c.patch_key(0, |b, h| put64(b, h.vheap_off + 8, check));
    c.expect_corrupt("segment padding byte set, hashes recomputed");
}

// ───────────────────────────── prefix16 ─────────────────────────────

#[test]
fn prefix16_wrong_byte_or_past_cp_len() {
    let base = t_prefix();
    control(&base, "t_prefix");
    for i in [0usize, 6] {
        let mut c = base.clone();
        c.patch_key(0, |b, _| b[0x30 + i] ^= 0x01);
        c.expect_corrupt(&format!("prefix16 byte {i} wrong"));
    }
    for i in [7usize, 15] {
        let mut c = base.clone();
        c.patch_key(0, |b, _| b[0x30 + i] = 0x01);
        c.expect_corrupt(&format!("prefix16 byte {i} non-zero past cp_len"));
    }
}

// ───────────────────────────── group position and run pages ─────────────────────────────

#[test]
fn run_passes_group_pages() {
    let base = t_mix();
    let mut c = base.clone();
    c.pages.pop();
    c.meta.group_pages -= 1;
    c.expect_corrupt("a group whose run passes group_pages");
    // At page level: the same key page under a context one page short.
    let mut ctx = base.meta.context();
    ctx.group_pages = 2;
    let got = parse_key_page(&base.pages[0], 0, &ctx);
    assert!(
        is_corruption(&got),
        "parse_key_page: run past group_pages: want Corruption, got {got:?}"
    );
    let mut c = base.clone();
    c.pages.pop();
    c.expect_corrupt("region one page short of its meta");
}

#[test]
fn run_page_flipped_value_byte() {
    named::run_page_flipped_value_byte();
}

#[test]
fn run_page_non_zero_padding_with_matching_rhash() {
    for at in [2404usize, 4095] {
        let mut c = t_mix();
        c.pages[2][at] = 0x01;
        c.rehash(0);
        assert_eq!(
            rhash(&c.pages[0], &hdr(&c.pages[0]), 1),
            run_hash(&c.pages[2]),
            "test bug: rhash not recomputed"
        );
        c.expect_corrupt(&format!("run padding byte {at} non-zero, rhash matching"));
        // At page level.
        let kp = parse_key_page(&c.pages[0], 0, &c.meta.context()).expect("parse");
        let got = kp.verify_run_page(1, &c.pages[2]);
        assert!(
            is_corruption(&got),
            "verify_run_page: padding byte {at}: want Corruption, got {got:?}"
        );
        let got = kp.verify_run_page(2, &c.pages[2]);
        assert!(
            is_corruption(&got),
            "verify_run_page(j = run_pages): want Corruption, got {got:?}"
        );
    }
}

#[test]
fn run_pages_swapped() {
    let mut c = t_mix();
    c.pages.swap(1, 2);
    c.expect_corrupt("two run pages of one group swapped");
    let base = t_two();
    control(&base, "t_two");
    let mut c = base.clone();
    c.pages.swap(1, 65);
    c.expect_corrupt("run pages of two groups swapped");
}

// ───────────────────────────── refs ─────────────────────────────

#[test]
fn ref_run_and_front_must_match_the_header() {
    named::ref_run_and_front_must_match_the_header();
}

#[test]
fn ref_last_key_and_seq_must_match() {
    let base = t_two();
    let w = Walk::open(&base.pages, base.meta).expect("open");
    let kp = parse_key_page(&base.pages[64], 64, &base.meta.context()).expect("parse");
    let mut bad = base.refs[1].clone();
    bad.last_seq += 1;
    assert!(is_corruption(&kp.check_ref(&bad)), "ref last_seq + 1");
    assert!(
        is_corruption(&w.group_at(&bad)),
        "group_at: ref last_seq + 1"
    );
    let mut bad = base.refs[1].clone();
    bad.last_key.push(b'z');
    assert!(is_corruption(&kp.check_ref(&bad)), "ref last_key changed");
    let mut bad = base.refs[1].clone();
    bad.page = 0;
    assert!(is_corruption(&kp.check_ref(&bad)), "ref names another page");
}

#[test]
fn get_requires_the_next_ref_after_cont_next() {
    let mut rng = SimRng::new(120);
    let mut m = Model::default();
    for v in 0..120u64 {
        m.put(
            b"hot-key",
            1000 + v,
            Kind::Value,
            &value_bytes(&mut rng, 100),
        );
    }
    let co = cfg_co(1024, 1024);
    let r = build(&m, &co, "120 versions");
    assert!(r.key_pages >= 3, "test bug: {} key pages", r.key_pages);
    let meta = meta_of(&r, &co, ID);
    let w = Walk::open(&r.pages, meta).expect("open");
    let got = w.get(&r.refs, b"hot-key", 1000).map(|g| g.map(|e| e.seq));
    assert!(
        matches!(got, Ok(Some(1000))),
        "control: oldest version, got {got:?}"
    );
    let mut refs = r.refs.clone();
    refs.remove(1);
    let got = w.get(&refs, b"hot-key", 1000).map(|g| g.map(|e| e.seq));
    assert!(
        is_corruption(&got),
        "fixed case \"ref after CONT_NEXT missing\": want Corruption, got {got:?}"
    );
}

#[test]
fn a_run_page_is_never_parsed_as_a_key_page() {
    // A user value that is a complete key page image, correctly checksummed
    // for (ID, page 1), stored as the group's first run value so that it
    // fills run page 0, logical page 1. The walk's frame class (key page or
    // run page) must refuse it; the frame class itself is G4's (§2.3).
    let mut inner = Model::default();
    inner.put(b"zz", 77, Kind::Value, b"forged value");
    let co = cfg_co(1024, 0);
    let it = build(&inner, &co, "forged image");
    let mut image = it.pages[0];
    put32(&mut image, 0xFF0, 1);
    reseal_id(&mut image);
    let mut m = Model::default();
    m.put(b"a", 1, Kind::Value, &image);
    m.put(b"b", 2, Kind::Value, b"inline");
    let r = build(&m, &co, "forged");
    assert_eq!(r.pages[1], image, "test bug: run page 1 is not the image");
    let w = Walk::open(&r.pages, meta_of(&r, &co, ID)).expect("forged: open");
    let all = w.scan().expect("forged: scan");
    assert_eq!(
        all[0].value,
        image.to_vec(),
        "the value reads back as a value"
    );
    let got = w.group(1);
    assert!(is_corruption(&got), "forged: group(1): got {got:?}");
    let forged = GroupRef {
        page: 1,
        run: 0,
        front: hdr(&image).vheap_off.div_ceil(64) as u8,
        last_key: b"zz".to_vec(),
        last_seq: 77,
    };
    let got = w.group_at(&forged);
    assert!(is_corruption(&got), "forged: group_at(page 1): got {got:?}");
    let got = w.get(&[forged], b"zz", MAX_SEQ);
    assert!(
        is_corruption(&got),
        "forged: get through page 1: got {got:?}"
    );
}

// ───────────────────────────── trailer, identity, continuity ─────────────────────────────

#[test]
fn key_page_trailer() {
    let base = t_two();
    for (at, v, what) in [
        (0xFF0usize, 3u8, "page_no wrong"),
        (0xFF4, 2, "page_type 2"),
        (0xFF4, 5, "page_type 5"),
        (0xFF5, 1, "codec 1"),
        (0xFF6, 1, "reserved non-zero"),
        (0xFE8, 0x55, "object_id wrong"),
    ] {
        let mut c = base.clone();
        c.patch_key(64, |b, _| b[at] = v);
        c.expect_corrupt(&format!("key page 64: {what}"));
    }
    let mut c = base.clone();
    c.pages[64][0x10] ^= 1;
    c.expect_corrupt("key page 64: checksum mismatch");
    let mut c = base.clone();
    c.patch_key(0, |b, h| put16(b, 0x02, h.flags | CONT_PREV));
    c.expect_corrupt("CONT_PREV on key page 0");
    let mut c = base.clone();
    c.patch_key(64, |b, h| put16(b, 0x02, h.flags | CONT_NEXT));
    c.expect_corrupt("CONT_NEXT on the last key page");
}

#[test]
fn wrong_object_identity_fails_every_key_page() {
    let base = t_mix();
    let mut ids = Vec::new();
    for f in 0..4 {
        let mut id = ID;
        match f {
            0 => id.store_uuid[15] ^= 1,
            1 => id.origin_shard ^= 1,
            2 => id.nonce ^= 1,
            _ => id.object_id ^= 1,
        }
        ids.push(id);
    }
    for id in ids {
        let mut c = base.clone();
        c.meta.identity = id;
        c.expect_corrupt(&format!("read as {id:?}"));
    }
}

#[test]
fn continuity_between_key_pages() {
    let first = abc();
    let second = Spec::three([b"echo", b"foxtrot", b"golf"], [20, 21, 22]);
    let two = |a: &Spec, b: &Spec, cont_next: bool| -> Case {
        let mut b0 = encode_at(a, 0);
        if cont_next {
            let f = hdr(&b0).flags;
            put16(&mut b0, 0x02, f | CONT_NEXT);
            reseal_id(&mut b0);
        }
        let b1 = encode_at(b, 1);
        let refs = vec![
            GroupRef {
                page: 0,
                run: 0,
                front: hdr(&b0).vheap_off.div_ceil(64) as u8,
                last_key: a.last().0,
                last_seq: a.last().1,
            },
            GroupRef {
                page: 1,
                run: 0,
                front: hdr(&b1).vheap_off.div_ceil(64) as u8,
                last_key: b.last().0,
                last_seq: b.last().1,
            },
        ];
        Case {
            pages: vec![b0, b1],
            meta: Meta {
                identity: ID,
                cutoffs: cut(1024, 0),
                key_pages: 2,
                group_pages: 2,
                large_pages: 0,
            },
            refs,
        }
    };
    control(&two(&first, &second, false), "two pages in order");
    let behind = Spec::three([b"bravo2", b"foxtrot", b"golf"], [20, 21, 22]);
    two(&first, &behind, false).expect_corrupt("page 1 starts before page 0 ends");
    two(&first, &second, true).expect_corrupt("CONT_NEXT, next page without CONT_PREV");
    // At page level.
    let ctx = two(&first, &second, false).meta.context();
    let p0 = parse_key_page(&encode_at(&first, 0), 0, &ctx).expect("parse 0");
    let p1 = parse_key_page(&encode_at(&behind, 1), 1, &ctx).expect("parse 1");
    assert!(
        is_corruption(&p1.check_after(&p0)),
        "check_after: out of order"
    );
}

// ───────────────────────────── every byte, and the fuzz ─────────────────────────────

#[test]
fn every_single_byte_flip_is_corruption() {
    let base = t_mix();
    control(&base, "t_mix");
    for p in 0..base.pages.len() {
        for at in 0..PAGE_SIZE {
            let mut pages = base.pages.clone();
            pages[p][at] ^= 1 << (at % 8);
            let got = read_scan(&pages, base.meta);
            assert!(
                is_corruption(&got),
                "fixed t_mix: flip of page {p} byte {at:#05x}: want Corruption, got {:?}",
                got.map(|e| e.len())
            );
        }
    }
    let base = t_large();
    for p in 0..base.pages.len() {
        let step = if p <= base.meta.group_pages as usize {
            3
        } else {
            61
        };
        for at in (0..PAGE_SIZE).step_by(step) {
            let mut pages = base.pages.clone();
            pages[p][at] ^= 0x80 >> (at % 8);
            let got = read_scan(&pages, base.meta);
            assert!(
                is_corruption(&got),
                "fixed t_large: flip of page {p} byte {at:#05x}: want Corruption, got {:?}",
                got.map(|e| e.len())
            );
        }
    }
}

#[test]
fn mutated_pages_with_valid_checksums_never_panic() {
    let cases = env_count("GLUON_G1_FUZZ", 300);
    let mut bases = vec![t_mix(), t_inline(), t_large(), t_prefix()];
    for seed in seeds(2).into_iter().take(1) {
        let m = random_model(seed, Shape::TenantEntityId, 12, 1024, 64, true);
        let co = cfg_co(1024, 64);
        bases.push(Case::of(&build(&m, &co, "fuzz random"), &co));
    }
    for seed in seeds(2) {
        let mut rng = SimRng::new(seed ^ 0xF034);
        for case in 0..cases {
            let base = &bases[rng.below(bases.len() as u64) as usize];
            let mut c = base.clone();
            let kps = key_page_numbers(&base.pages, base.meta.group_pages);
            let group_pages = base.meta.group_pages as usize;
            let p = rng.below(group_pages as u64) as usize;
            let key_page = *kps.iter().rev().find(|&&k| k as usize <= p).unwrap() as usize;
            let mut desc = format!("page {p}");
            for _ in 0..(1 + rng.below(4)) {
                let at = if p == key_page && rng.chance(1, 2) {
                    rng.below(0x100) as usize
                } else if p == key_page {
                    rng.below(PAYLOAD_END as u64) as usize
                } else {
                    rng.below(PAGE_SIZE as u64) as usize
                };
                let v = match rng.below(4) {
                    0 => 0,
                    1 => 0xFF,
                    _ => rng.next_u64() as u8,
                };
                c.pages[p][at] = v;
                desc.push_str(&format!(" [{at:#05x}]={v:#04x}"));
            }
            if p == key_page {
                let seed_obj = c.seed();
                reseal(&mut c.pages[p], seed_obj);
            } else {
                c.rehash(key_page);
            }
            let before = allocated();
            let got = catch_unwind(AssertUnwindSafe(|| {
                parse_key_page(&c.pages[key_page], key_page as u32, &c.meta.context()).map(|_| ())
            }));
            let used = allocated() - before;
            if let Err(e) = got {
                panic!(
                    "seed {seed} case {case}: parse_key_page panicked on {desc}: {}",
                    panic_text(e.as_ref())
                );
            }
            assert!(
                used <= PARSE_ALLOC_MAX,
                "seed {seed} case {case}: parse_key_page allocated {used} bytes on {desc}"
            );
            let got = catch_unwind(AssertUnwindSafe(|| c.read()));
            if let Err(e) = got {
                panic!(
                    "seed {seed} case {case}: the walk panicked on {desc}: {}",
                    panic_text(e.as_ref())
                );
            }
        }
    }
}

// ───────────────────────────── one rule each, at page level (review round 1) ─────────────────────────────
//
// Each case below is a key page with a valid checksum that breaks exactly
// one rule of §1.8 and keeps every other rule true, so it is rejected by
// the rule it names. `Error::Corruption` carries only a message, so the
// error type cannot tell rules apart; instead each case was shown to pass
// with the parser as it is and to fail with that one rule disabled (the
// review's mutants, named in each comment). Where a nearby case above is
// rejected by an earlier rule (the walk's ref, the group position, or the
// large `check`), the case here reads the page itself.

/// The context of a one-page table at `(C, O)` = (1,024, 0) with no large
/// region.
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

/// An oracle entry with an empty inline value.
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

/// `es` encoded by the spec oracle as key page `page_no` of `ID`, sealed.
fn encode_entries(es: &[OEntry], cont_next: bool, page_no: u32) -> PageBuf {
    encode_key_page(es, cont_next, page_no, ID.object_id, seed_of(&ID)).0
}

/// `parse_key_page`, where a panic or an allocation above
/// [`PARSE_ALLOC_MAX`] fails the test.
#[track_caller]
fn parse_bounded(
    b: &PageBuf,
    page_no: u32,
    ctx: &TableContext,
    what: &str,
) -> Result<KeyPage, Error> {
    let before = allocated();
    let got = catch_unwind(AssertUnwindSafe(|| parse_key_page(b, page_no, ctx)));
    let used = allocated() - before;
    let got = got.unwrap_or_else(|e| {
        panic!(
            "fixed case \"{what}\": parse_key_page panicked: {}",
            panic_text(e.as_ref())
        )
    });
    assert!(
        used <= PARSE_ALLOC_MAX,
        "fixed case \"{what}\": parse_key_page allocated {used} bytes"
    );
    got
}

#[track_caller]
fn want_corrupt<T: std::fmt::Debug>(got: &Result<T, Error>, what: &str) {
    assert!(
        is_corruption(got),
        "fixed case \"{what}\": want Corruption, got {got:?}"
    );
}

#[test]
fn n_of_257_on_an_otherwise_consistent_page() {
    // P02 (n ≤ 256 not checked) panics in the entry loop. Keys "k000" ..:
    // cp_len 1, three head bytes each, no suffix; 257 entries fit the
    // payload (17 groups end at 0x900).
    let keys = |n: usize| -> Vec<OEntry> {
        (0..n)
            .map(|i| oe(format!("k{i:03}").as_bytes(), 5))
            .collect()
    };
    let ctx = one_page_ctx();
    parse_bounded(&encode_entries(&keys(256), false, 0), 0, &ctx, "n = 256")
        .expect("control: 256 entries parse");
    let got = parse_bounded(&encode_entries(&keys(257), false, 0), 0, &ctx, "n = 257");
    want_corrupt(&got, "n = 257, every other field consistent");
}

#[test]
fn key_of_1025_bytes_with_cp_len_0() {
    // P18 (the per-key 1,024-byte bound). cp_len is 0, so only the key's
    // own length breaks a rule.
    let ctx = one_page_ctx();
    let ok = [oe(&[b'a'; 1024], 5), oe(b"b", 5)];
    parse_bounded(&encode_entries(&ok, false, 0), 0, &ctx, "1,024-byte key")
        .expect("control: a 1,024-byte key parses");
    let bad = [oe(&[b'a'; 1025], 5), oe(b"b", 5)];
    let b = encode_entries(&bad, false, 0);
    assert_eq!(hdr(&b).cp, 0, "test bug: cp_len");
    let got = parse_bounded(&b, 0, &ctx, "1,025-byte key");
    want_corrupt(&got, "a 1,025-byte key, cp_len 0");
}

#[test]
fn seq_max_above_max_seq_at_page_level() {
    // P08. `canonical_seq_base_and_max_are_entry_seqs` has this page too, but
    // its walk also rejects it through the ref's last seq; here the page is
    // parsed alone. Seqs top - 2 ..= top: seq_base, seq_max and the deltas
    // are all consistent.
    let ctx = one_page_ctx();
    let page = |top: u64| {
        encode_entries(
            &[
                oe(b"alpha", top - 2),
                oe(b"bravo", top - 1),
                oe(b"charlie", top),
            ],
            false,
            0,
        )
    };
    parse_bounded(&page(MAX_SEQ), 0, &ctx, "seq_max = MAX_SEQ").expect("control: MAX_SEQ");
    let b = page(MAX_SEQ + 1);
    assert_eq!(hdr(&b).seq_max, MAX_SEQ + 1, "test bug: seq_max");
    let got = parse_bounded(&b, 0, &ctx, "seq_max = MAX_SEQ + 1");
    want_corrupt(&got, "seq_max = MAX_SEQ + 1");
}

#[test]
fn same_key_on_entry_0_must_equal_cont_prev() {
    // P21. Entry 0's SAME_KEY bit and the header's CONT_PREV, each set
    // without the other.
    let ctx = one_page_ctx();
    let es = [oe(b"alpha", 7), oe(b"bravo", 8)];
    let base = encode_entries(&es, false, 0);
    parse_bounded(&base, 0, &ctx, "control").expect("control");
    let mut b = base;
    b[kinds_at(0)] |= SAME_KEY;
    reseal_id(&mut b);
    let got = parse_bounded(&b, 0, &ctx, "SAME_KEY on entry 0, CONT_PREV clear");
    want_corrupt(&got, "SAME_KEY on entry 0, CONT_PREV clear");
    let mut b = base;
    put16(&mut b, 0x02, hdr(&base).flags | CONT_PREV);
    reseal_id(&mut b);
    let got = parse_bounded(&b, 0, &ctx, "CONT_PREV, entry 0's SAME_KEY clear");
    want_corrupt(&got, "CONT_PREV, entry 0's SAME_KEY clear");
}

#[test]
fn equal_key_and_seq_twice_in_a_page() {
    // P22: internal order needs a strictly falling seq within a key.
    let ctx = one_page_ctx();
    let mut es = [oe(b"alpha", 7), oe(b"alpha", 6)];
    es[1].same_key = true;
    parse_bounded(&encode_entries(&es, false, 0), 0, &ctx, "seq 7 then 6")
        .expect("control: seq 7 then 6");
    es[1].seq = 7;
    let got = parse_bounded(&encode_entries(&es, false, 0), 0, &ctx, "(alpha, 7) twice");
    want_corrupt(&got, "(alpha, 7) twice");
}

#[test]
fn same_key_on_a_different_key() {
    // P23: SAME_KEY on an entry whose key is greater than the previous one.
    let ctx = one_page_ctx();
    let mut es = [oe(b"alpha", 7), oe(b"bravo", 6)];
    parse_bounded(&encode_entries(&es, false, 0), 0, &ctx, "control").expect("control");
    es[1].same_key = true;
    let got = parse_bounded(&encode_entries(&es, false, 0), 0, &ctx, "SAME_KEY on bravo");
    want_corrupt(&got, "SAME_KEY on a key that differs from the previous one");
}

/// Sets `vend[at]` of `base`'s key page 0 to `v`, re-seals it, and requires
/// `Corruption` from the parser.
#[track_caller]
fn vend_case(base: &Case, at: usize, v: u16, what: &str) {
    let ctx = base.meta.context();
    parse_bounded(&base.pages[0], 0, &ctx, what).expect("control");
    let mut b = base.pages[0];
    let h = hdr(&b);
    put16(&mut b, h.vend_off + 2 * at, v);
    reseal_id(&mut b);
    let got = parse_bounded(&b, 0, &ctx, what);
    want_corrupt(&got, what);
}

#[test]
fn large_slot_past_the_value_heap() {
    // P24 (vend ≤ vheap_len) panics slicing the reference. t_large: vend =
    // [10, 26], vheap_len 26; [11, 27] gives "a" an 11-byte inline value and
    // "b" a 16-byte slot that ends one byte past the value heap.
    let base = t_large();
    let mut b = base.pages[0];
    let h = hdr(&b);
    assert_eq!(
        (vend(&b, &h, 0), vend(&b, &h, 1), h.vheap_len),
        (10, 26, 26),
        "test bug: t_large's value heap"
    );
    put16(&mut b, h.vend_off, 11);
    put16(&mut b, h.vend_off + 2, 27);
    reseal_id(&mut b);
    let got = parse_bounded(&b, 0, &base.meta.context(), "large slot past vheap");
    want_corrupt(&got, "a large slot ending past the value heap");
}

#[test]
fn tombstone_with_a_one_byte_slot() {
    // P29. "a" inline "xyz", "b" a tombstone: vend = [3, 3] becomes [2, 3].
    let mut m = Model::default();
    m.put(b"a", 5, Kind::Value, b"xyz");
    m.put(b"b", 6, Kind::Tombstone, &[]);
    let co = cfg_co(1024, 0);
    let base = Case::of(&build(&m, &co, "tombstone slot"), &co);
    vend_case(&base, 0, 2, "a tombstone with a 1-byte value-heap slot");
}

#[test]
fn run_value_with_a_one_byte_slot() {
    // P30. "a" inline 100 B, "b" a 1,500 B RunValue: vend = [100, 100]
    // becomes [99, 100].
    let mut rng = SimRng::new(9);
    let mut m = Model::default();
    m.put(b"a", 5, Kind::Value, &value_bytes(&mut rng, 100));
    m.put(b"b", 6, Kind::Value, &value_bytes(&mut rng, 1500));
    let co = cfg_co(1024, 0);
    let base = Case::of(&build(&m, &co, "run slot"), &co);
    vend_case(&base, 0, 99, "a RunValue with a 1-byte value-heap slot");
}

#[test]
fn large_slot_of_17_bytes() {
    // P32 (a large slot is exactly 16 bytes). "a" large, "b" inline 10 B:
    // vend = [16, 26] becomes [17, 26]; the slot's first 16 bytes are still
    // the real reference.
    let mut rng = SimRng::new(3);
    let mut m = Model::default();
    m.put(b"a", 6, Kind::Value, &value_bytes(&mut rng, 65_537));
    m.put(b"b", 5, Kind::Value, &value_bytes(&mut rng, 10));
    let co = cfg_co(1024, 0);
    let base = Case::of(&build(&m, &co, "17-byte large slot"), &co);
    let h = hdr(&base.pages[0]);
    assert_eq!(vend(&base.pages[0], &h, 0), 16, "test bug: vend[0]");
    vend_case(&base, 0, 17, "a 17-byte large slot");
}

#[test]
fn run_pages_one_more_than_ceil_on_a_group_that_is_not_last() {
    // P48. In `run_pages_out_of_range_or_disagreeing_with_rend` the group
    // is the region's last, so the group-position rule rejects run_pages =
    // 3 first. Here the context has room for a third run page.
    let base = t_mix();
    let mut ctx = base.meta.context();
    ctx.group_pages = 100;
    parse_bounded(&base.pages[0], 0, &ctx, "control").expect("control");
    let mut b = base.pages[0];
    assert_eq!(hdr(&b).run_pages, 2, "test bug: run_pages");
    put16(&mut b, 0x16, 3);
    reseal_id(&mut b);
    let got = parse_bounded(&b, 0, &ctx, "run_pages = ceil + 1, group not last");
    want_corrupt(
        &got,
        "run_pages = ceil(rend[n-1] / 4096) + 1, group not last",
    );
}

/// t_large with b's reference `len` set to `len`: the parser's verdict on
/// key page 0, then (if it accepts) `read_large` over the region.
fn large_len_case(len: u32, what: &str) -> (Result<(), Error>, Result<(), Error>) {
    let base = t_large();
    let ctx = base.meta.context();
    let mut b = base.pages[0];
    let h = hdr(&b);
    let at = h.vheap_off + vend(&b, &h, 0) + 4;
    put32(&mut b, at, len);
    reseal_id(&mut b);
    let parsed = parse_bounded(&b, 0, &ctx, what);
    let large = &base.pages[base.meta.group_pages as usize..];
    let read = match &parsed {
        Ok(kp) => {
            let ValueLoc::Large(lr) = kp.entries()[1].value else {
                panic!("{what}: test bug: entry 1 is not large");
            };
            match catch_unwind(AssertUnwindSafe(|| {
                read_large(&lr, large, &ctx).map(|_| ())
            })) {
                Ok(r) => r,
                Err(e) => panic!(
                    "fixed case \"{what}\": read_large panicked: {}",
                    panic_text(e.as_ref())
                ),
            }
        }
        Err(_) => Ok(()),
    };
    (parsed.map(|_| ()), read)
}

#[test]
fn large_len_65536_is_rejected_by_the_parser() {
    // P49. `large_reference_fields` has this case through the walk, where
    // read_large's `check` also rejects it; the parser must reject it
    // itself (the extent of a 65,536-byte value would fit the region).
    let (parsed, read) = large_len_case(65_537, "len 65,537");
    assert!(
        parsed.is_ok() && read.is_ok(),
        "control: {parsed:?} {read:?}"
    );
    let (parsed, _) = large_len_case(65_536, "len 65,536");
    want_corrupt(&parsed, "parse_key_page: large len 65,536");
}

#[test]
fn large_extent_one_page_past_the_region() {
    // P50 (the extent bound) panics in read_large. len = 65,537 + 4,096: a
    // directory page, 16 pages of segment 0, 2 of segment 1 = 19 pages in a
    // large region of 18.
    let (parsed, _) = large_len_case(65_537 + 4096, "extent of 19 pages");
    want_corrupt(&parsed, "parse_key_page: extent one page past large_pages");
}

/// Two key pages of `ID` at pages 0 and 1, `p0` with CONT_NEXT, each parsed
/// on its own.
fn two_pages(p0: &[OEntry], p1: &[OEntry]) -> (KeyPage, KeyPage) {
    let mut ctx = one_page_ctx();
    ctx.group_pages = 2;
    let k0 = parse_bounded(&encode_entries(p0, true, 0), 0, &ctx, "page 0").expect("page 0");
    let k1 = parse_bounded(&encode_entries(p1, false, 1), 1, &ctx, "page 1").expect("page 1");
    (k0, k1)
}

#[test]
fn check_after_rejects_a_rising_seq_of_one_key_across_pages() {
    // P52. Page 0 ends with (k, 7) and CONT_NEXT; page 1 starts with (k, 8)
    // and CONT_PREV. Each page is consistent alone.
    let p0 = [oe(b"a", 9), oe(b"k", 7)];
    let mut p1 = [oe(b"k", 6), oe(b"z", 1)];
    p1[0].same_key = true;
    let (k0, k1) = two_pages(&p0, &p1);
    k1.check_after(&k0).expect("control: (k, 7) then (k, 6)");
    p1[0].seq = 8;
    let (k0, k1) = two_pages(&p0, &p1);
    want_corrupt(&k1.check_after(&k0), "(k, 7) then (k, 8) across pages");
    p1[0].seq = 7;
    let (k0, k1) = two_pages(&p0, &p1);
    want_corrupt(&k1.check_after(&k0), "(k, 7) twice across pages");
}

#[test]
fn check_after_rejects_cont_prev_joining_different_keys() {
    // P67. Page 0 ends with k and CONT_NEXT; page 1 starts with m, SAME_KEY
    // and CONT_PREV agreeing: in order, but the continuation joins two keys.
    let p0 = [oe(b"a", 9), oe(b"k", 7)];
    let mut p1 = [oe(b"m", 8), oe(b"z", 1)];
    p1[0].same_key = true;
    let (k0, k1) = two_pages(&p0, &p1);
    want_corrupt(&k1.check_after(&k0), "CONT_NEXT/CONT_PREV joining k and m");
}

#[test]
fn check_first_rejects_cont_prev_on_a_consistent_page() {
    // P65. `key_page_trailer` sets CONT_PREV alone, which the parser rejects
    // first (entry 0's SAME_KEY disagrees). Here entry 0 has SAME_KEY, so
    // the page parses and only key page 0's rule rejects it.
    let ctx = one_page_ctx();
    let plain = [oe(b"k", 7), oe(b"z", 1)];
    let kp = parse_bounded(&encode_entries(&plain, false, 0), 0, &ctx, "control").expect("control");
    kp.check_first().expect("control: CONT_PREV clear");
    let mut es = plain.clone();
    es[0].same_key = true;
    let b = encode_entries(&es, false, 0);
    assert_ne!(hdr(&b).flags & CONT_PREV, 0, "test bug: CONT_PREV");
    let kp = parse_bounded(&b, 0, &ctx, "CONT_PREV and SAME_KEY on key page 0")
        .expect("a consistent CONT_PREV page parses");
    want_corrupt(&kp.check_first(), "CONT_PREV on key page 0");
}
