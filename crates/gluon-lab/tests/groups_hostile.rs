//! Slice 027, acceptance 2: hostile pages (design 04 §1.8, §1.9).
//!
//! Each case breaks one rule, with every checksum and hash recomputed unless
//! the hash itself is what the case tests, and must give
//! `Error::Corruption`, never a panic. The reader is driven through
//! `read_all` (open, scan, every group through the fence, gets), so a case
//! may fail at any of those steps.
//!
//! The §1.9 cases that apply to a page reader are covered. The lab has no
//! index pages and no footer page, so:
//! - the index level 0 cases become [`GroupRef`] cases: `run` and `front`
//!   bytes that disagree with the key page, and a ref that names a run page;
//!   overlapping children and the 1- and 3-byte values have no lab
//!   counterpart;
//! - the footer cases become [`TableMeta`] cases. `inline_max = 2,049` and
//!   `old_inline_max > inline_max` cannot be expressed: `Cutoffs` is only
//!   made by `Cutoffs::new`, which rejects them (`groups_builder`).
//!
//! Then: every single-byte flip of every page is `Corruption`; and a seeded
//! mutation fuzz (in place of a proptest: `gluon-lab` has no `proptest`
//! dev-dependency) mutates random bytes, re-seals the checksums and hashes,
//! and requires that the reader never panics. `GLUON_P3_FUZZ` sets the cases
//! per seed (default 300); every failure names its seed and case.

mod groups_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use groups_util::*;

#[derive(Clone)]
struct Case {
    pages: Vec<Page>,
    meta: TableMeta,
    fence: Vec<GroupRef>,
}

impl Case {
    fn of(t: &GroupTable) -> Case {
        Case {
            pages: t.pages.clone(),
            meta: t.meta,
            fence: t.fence.clone(),
        }
    }

    fn read(&self) -> Result<(), Error> {
        read_all(&self.pages, self.meta, &self.fence)
    }

    /// Applies `f` to key page `p` and re-seals its checksum.
    fn patch_key(&mut self, p: usize, f: impl FnOnce(&mut [u8; PAGE_SIZE], &Hdr)) -> &mut Case {
        let b = self.pages[p].bytes_mut();
        let h = hdr(b);
        f(b, &h);
        reseal(b, seed_of(self.meta.object_id, self.meta.nonce));
        self
    }

    /// Recomputes `rhash` of the key page at `p` from its run pages, then
    /// re-seals it.
    fn rehash(&mut self, p: usize) -> &mut Case {
        let h = hdr(self.pages[p].bytes());
        let hashes: Vec<u64> = (0..h.run_pages.min(64))
            .map(|j| run_hash(self.pages[p + 1 + j].bytes()))
            .collect();
        self.patch_key(p, |b, h| {
            for (j, x) in hashes.iter().enumerate() {
                if h.rhash_off + 8 * j + 8 <= PAYLOAD_END {
                    put64(b, h.rhash_off + 8 * j, *x);
                }
            }
        })
    }

    #[track_caller]
    fn expect_corrupt(&self, what: &str) {
        let got = self.read();
        assert!(
            is_corruption(&got),
            "fixed case \"{what}\": want Corruption, got {got:?}"
        );
    }
}

#[track_caller]
fn control(c: &Case, what: &str) {
    let got = c.read();
    assert!(
        got.is_ok(),
        "fixed control \"{what}\": the unmodified table must read, got {got:?}"
    );
}

/// One key page with inline values, two run pages, a tombstone:
/// a 100 B, b run 1,500, c tombstone, d run 3,000, e run 2,000, f 50 B.
/// `rend` = [0, 1500, 1500, 4500, 6500, 6500]; the last run page is zero
/// from 2,404.
fn t_mix() -> GroupTable {
    let mut rng = SimRng::new(1);
    let mut m = Model::default();
    m.put(b"a", 10, Kind::Value, &value_bytes(&mut rng, 100));
    m.put(b"b", 11, Kind::Value, &value_bytes(&mut rng, 1500));
    m.put(b"c", 12, Kind::Tombstone, &[]);
    m.put(b"d", 13, Kind::Value, &value_bytes(&mut rng, 3000));
    m.put(b"e", 14, Kind::Value, &value_bytes(&mut rng, 2000));
    m.put(b"f", 15, Kind::Value, &value_bytes(&mut rng, 50));
    let t = build(&m, 1024, 0, "t_mix");
    assert_eq!(t.meta.group_pages, 3, "t_mix: group_pages");
    assert_eq!(hdr(t.pages[0].bytes()).run_pages, 2, "t_mix: run_pages");
    t
}

fn t_inline() -> GroupTable {
    let mut rng = SimRng::new(2);
    let mut m = Model::default();
    for k in [b"a", b"b", b"c", b"d", b"e"] {
        m.put(k, 5, Kind::Value, &value_bytes(&mut rng, 100));
    }
    build(&m, 1024, 0, "t_inline")
}

/// "a" inline 10 B, "b" large 65,537 B.
fn t_large() -> GroupTable {
    let mut rng = SimRng::new(3);
    let mut m = Model::default();
    m.put(b"a", 5, Kind::Value, &value_bytes(&mut rng, 10));
    m.put(b"b", 6, Kind::Value, &value_bytes(&mut rng, 65_537));
    let t = build(&m, 1024, 0, "t_large");
    assert_eq!(t.meta.large_pages, 18, "t_large: large_pages");
    t
}

/// 33 values of 8,000 B: group 0 at 0 with 63 run pages, group 1 at 64 with 2.
fn t_two() -> GroupTable {
    let mut rng = SimRng::new(4);
    let mut m = Model::default();
    for i in 0..33u64 {
        m.put(
            format!("k{i:03}").as_bytes(),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, 8000),
        );
    }
    let t = build(&m, 1024, 0, "t_two");
    assert_eq!(key_page_numbers(&t), vec![0, 64], "t_two: key pages");
    t
}

// ───────────────────────────── run_pages and HAS_RUN ─────────────────────────────

#[test]
fn run_pages_out_of_range_or_disagreeing_with_rend() {
    let base = Case::of(&t_mix());
    control(&base, "t_mix");
    for (v, what) in [
        (65u16, "run_pages = 65"),
        (3, "run_pages one more"),
        (1, "run_pages one less"),
        (0, "run_pages 0 with HAS_RUN"),
    ] {
        let mut c = base.clone();
        c.patch_key(0, |b, _| put16(b, 0x16, v));
        c.expect_corrupt(what);
    }
}

#[test]
fn has_run_must_match_kind_4() {
    let mut c = Case::of(&t_mix());
    c.patch_key(0, |b, h| put16(b, 0x02, h.flags & !HAS_RUN));
    c.expect_corrupt("HAS_RUN clear with a kind 4");

    let base = Case::of(&t_inline());
    control(&base, "t_inline");
    let mut c = base.clone();
    c.patch_key(0, |b, h| put16(b, 0x02, h.flags | HAS_RUN));
    c.expect_corrupt("HAS_RUN set with no kind 4");
}

#[test]
fn unknown_flag_bits() {
    for bit in 7..16 {
        let mut c = Case::of(&t_mix());
        c.patch_key(0, |b, h| put16(b, 0x02, h.flags | (1 << bit)));
        c.expect_corrupt(&format!("flag bit {bit}"));
    }
}

// ───────────────────────────── rend ─────────────────────────────

#[test]
fn rend_decreasing() {
    let mut c = Case::of(&t_mix());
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
    let t = build(&m, 0, 0, "rend step");
    let base = Case::of(&t);
    control(&base, "rend step");
    let mut c = base.clone();
    c.patch_key(0, |b, h| {
        assert_eq!(rend(b, h, 0), 2);
        put32(b, h.rend_off, 1)
    });
    c.expect_corrupt("rend step of 65,537");
}

#[test]
fn rend_step_on_a_tombstone() {
    let mut c = Case::of(&t_mix());
    // Entry 2 is the tombstone "c": give it 100 bytes of the run.
    c.patch_key(0, |b, h| put32(b, h.rend_off + 4 * 2, 1600));
    c.expect_corrupt("rend step on a Tombstone");
}

#[test]
fn rend_step_on_an_inline_value() {
    let mut c = Case::of(&t_mix());
    // Entry 0 is "a", inline: give it 10 bytes of the run.
    c.patch_key(0, |b, h| put32(b, h.rend_off, 10));
    c.expect_corrupt("rend step on an inline Value");
}

#[test]
fn rend_last_is_u32_max() {
    let mut c = Case::of(&t_mix());
    c.patch_key(0, |b, h| put32(b, h.rend_off + 4 * (h.n - 1), u32::MAX));
    c.expect_corrupt("rend[n-1] = u32::MAX");
}

// ───────────────────────────── offsets and zeros ─────────────────────────────

#[test]
fn section_offsets_off_by_8() {
    let base = Case::of(&t_mix());
    for (field, name) in [(0x2Cusize, "rend_off"), (0x2E, "rhash_off")] {
        for delta in [8i32, -8] {
            let mut c = base.clone();
            c.patch_key(0, |b, _| {
                let v = le16(b, field) as i32 + delta;
                put16(b, field, v as u16)
            });
            c.expect_corrupt(&format!("{name} {delta:+}"));
        }
    }
    // rend_off and rhash_off set on a page without runs.
    for field in [0x2Cusize, 0x2E] {
        let mut c = Case::of(&t_inline());
        c.patch_key(0, |b, h| put16(b, field, h.kheap_off as u16));
        c.expect_corrupt(&format!("offset {field:#x} non-zero without HAS_RUN"));
    }
}

#[test]
fn non_zero_byte_after_rhash() {
    let mut c = Case::of(&t_mix());
    c.patch_key(0, |b, h| {
        let at = h.rhash_off + 8 * h.run_pages;
        assert!(at < PAYLOAD_END);
        b[at] = 1;
    });
    c.expect_corrupt("non-zero byte between rhash and 0xFE8");
    let mut c = Case::of(&t_mix());
    c.patch_key(0, |b, _| b[PAYLOAD_END - 1] = 0x80);
    c.expect_corrupt("non-zero byte just before 0xFE8");
}

#[test]
fn non_zero_byte_between_sections() {
    // t_mix: the value heap holds 150 bytes, so 2 bytes of padding lie
    // between it and rhash.
    let mut c = Case::of(&t_mix());
    c.patch_key(0, |b, h| {
        let at = h.vheap_off + h.vheap_len;
        assert!(at < h.rhash_off, "test bug: no gap before rhash");
        b[at] = 1;
    });
    c.expect_corrupt("non-zero byte between the value heap and rhash");
}

// ───────────────────────────── kinds agree with lengths ─────────────────────────────

/// Builds `m` at `(bc, bo)` and reads it as if built at `(rc, ro)`.
fn reread(m: &Model, (bc, bo): (usize, usize), (rc, ro): (usize, usize), what: &str) {
    let t = build(m, bc, bo, what);
    let base = Case::of(&t);
    control(&base, what);
    let mut c = base.clone();
    c.meta.cutoffs = cut(rc, ro);
    c.expect_corrupt(what);
}

#[test]
fn kinds_must_agree_with_lengths_under_c_and_o() {
    let mut rng = SimRng::new(6);
    for cc in [1usize, 100, 1024, 2047] {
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
    // An older version inline (non-empty) read with O = 0.
    let mut m = Model::default();
    m.put(b"k", 2, Kind::Value, &value_bytes(&mut rng, 10));
    m.put(b"k", 1, Kind::Value, &value_bytes(&mut rng, 10));
    reread(
        &m,
        (100, 100),
        (100, 0),
        "an inline non-empty value with SAME_KEY set and O = 0",
    );
    // An older version in the run read with O = C.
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
            let mut c = Case::of(&t_mix());
            c.patch_key(0, |b, _| {
                let at = kinds_at(entry);
                b[at] = (b[at] & !0x07) | code
            });
            c.expect_corrupt(&format!("kind code {code} on entry {entry}"));
        }
    }
}

#[test]
fn kinds_bit_6_set() {
    let mut c = Case::of(&t_mix());
    c.patch_key(0, |b, _| b[kinds_at(1)] |= 0x40);
    c.expect_corrupt("kinds bit 6");
}

// ───────────────────────────── large references ─────────────────────────────

#[test]
fn large_slot_of_15_bytes() {
    // vend[0] grows by one: "a" becomes 11 bytes (still inline under C) and
    // the large slot shrinks to 15.
    let base = Case::of(&t_large());
    control(&base, "t_large");
    let mut c = base.clone();
    c.patch_key(0, |b, h| {
        assert_eq!(vend(b, h, 0), 10);
        put16(b, h.vend_off, 11)
    });
    c.expect_corrupt("a 15-byte large slot");
}

#[test]
fn large_reference_fields() {
    let base = Case::of(&t_large());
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
    let base = Case::of(&t_large());
    let dir = base.meta.group_pages as usize;
    // A flipped segment byte, padding included.
    for (page, at) in [(dir + 1, 0usize), (dir + 17, 1), (dir + 17, 4095)] {
        let mut c = base.clone();
        c.pages[page].bytes_mut()[at] ^= 0x10;
        c.expect_corrupt(&format!("segment page {page} byte {at}"));
    }
    // A directory page with the wrong page_type, re-sealed.
    let mut c = base.clone();
    c.pages[dir].bytes_mut()[0xFF4] = 1;
    reseal_default(c.pages[dir].bytes_mut());
    c.expect_corrupt("directory page_type 1");
    // A directory entry changed, re-sealed (the reference's check catches it).
    let mut c = base.clone();
    c.pages[dir].bytes_mut()[0] ^= 1;
    reseal_default(c.pages[dir].bytes_mut());
    c.expect_corrupt("directory entry changed");
    // A non-zero byte past the directory's entries, re-sealed.
    let mut c = base.clone();
    c.pages[dir].bytes_mut()[8 * 2] = 1;
    reseal_default(c.pages[dir].bytes_mut());
    c.expect_corrupt("directory payload past its entries");
}

// ───────────────────────────── prefix16 ─────────────────────────────

fn t_prefix() -> GroupTable {
    let mut m = Model::default();
    for k in ["prefix/a1", "prefix/a2", "prefix/b3"] {
        m.put(k.as_bytes(), 1, Kind::Value, b"value");
    }
    let t = build(&m, 1024, 0, "t_prefix");
    assert_eq!(hdr(t.pages[0].bytes()).cp, 7, "t_prefix: cp_len");
    t
}

#[test]
fn prefix16_wrong_byte_or_past_cp_len() {
    let base = Case::of(&t_prefix());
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
    let base = Case::of(&t_mix());
    let mut c = base.clone();
    c.pages.pop();
    c.meta.group_pages -= 1;
    c.expect_corrupt("a group whose run passes group_pages");

    let mut c = base.clone();
    c.pages.pop();
    c.expect_corrupt("table one page short of its meta");
}

#[test]
fn run_page_flipped_value_byte() {
    for (page, at) in [(1usize, 0usize), (1, 4095), (2, 100), (2, 2403)] {
        let mut c = Case::of(&t_mix());
        c.pages[page].bytes_mut()[at] ^= 0x04;
        c.expect_corrupt(&format!("run page {page} byte {at} flipped"));
    }
}

#[test]
fn run_page_non_zero_padding_with_matching_rhash() {
    for at in [2404usize, 4095] {
        let mut c = Case::of(&t_mix());
        c.pages[2].bytes_mut()[at] = 0x01;
        c.rehash(0);
        assert_eq!(
            rhash(c.pages[0].bytes(), &hdr(c.pages[0].bytes()), 1),
            run_hash(c.pages[2].bytes()),
            "test bug: rhash not recomputed"
        );
        c.expect_corrupt(&format!("run padding byte {at} non-zero, rhash matching"));
    }
}

#[test]
fn run_pages_swapped() {
    let mut c = Case::of(&t_mix());
    c.pages.swap(1, 2);
    c.expect_corrupt("two run pages of one group swapped");

    let base = Case::of(&t_two());
    control(&base, "t_two");
    let mut c = base.clone();
    c.pages.swap(1, 65);
    c.expect_corrupt("run pages of two groups swapped");
}

// ───────────────────────────── fence and index refs ─────────────────────────────

#[test]
fn fence_run_and_front_must_match_the_header() {
    let t = t_mix();
    let base = Case::of(&t);
    let r = Reader::open(&t.pages, t.meta).expect("t_mix: open");
    let good = t.fence[0].clone();
    assert!(r.group_at(&good).is_ok(), "t_mix: group_at(fence[0])");
    let mut bad = Vec::new();
    for d in [1i32, -1] {
        let mut f = good.clone();
        f.run = (f.run as i32 + d) as u8;
        bad.push((f, format!("fence run {d:+}")));
        let mut f = good.clone();
        f.front = (f.front as i32 + d) as u8;
        bad.push((f, format!("fence front {d:+}")));
    }
    for (f, what) in bad {
        let got = r.group_at(&f);
        assert!(
            is_corruption(&got),
            "fixed case \"{what}\": group_at: want Corruption, got {got:?}"
        );
        let fence = vec![f];
        let got = r.get(&fence, b"b", MAX_SEQ);
        assert!(
            is_corruption(&got),
            "fixed case \"{what}\": get: want Corruption, got {got:?}"
        );
        let mut c = base.clone();
        c.fence = fence;
        c.expect_corrupt(&what);
    }
}

#[test]
fn a_run_page_is_never_parsed_as_a_key_page() {
    // A user value that is a complete key page image, correctly checksummed
    // for (OBJECT_ID, page 1), stored as the group's first run value so that
    // it fills run page 0, logical page 1.
    let mut inner = Model::default();
    inner.put(b"zz", 77, Kind::Value, b"forged value");
    let it = build(&inner, 1024, 0, "forged image");
    let mut image = *it.pages[0].bytes();
    put32(&mut image, 0xFF0, 1);
    reseal_default(&mut image);

    let mut m = Model::default();
    m.put(b"a", 1, Kind::Value, &image);
    m.put(b"b", 2, Kind::Value, b"inline");
    let t = build(&m, 1024, 0, "forged");
    assert_eq!(
        t.pages[1].bytes(),
        &image,
        "test bug: run page 1 is not the image"
    );
    let r = Reader::open(&t.pages, t.meta).expect("forged: open");
    let all = r.scan().expect("forged: scan");
    assert_eq!(
        all[0].value,
        image.to_vec(),
        "forged: the value reads back as a value"
    );

    let got = r.group(1);
    assert!(
        is_corruption(&got),
        "forged: group(1) must be Corruption, got {got:?}"
    );
    let forged = GroupRef {
        page: 1,
        run: 0,
        front: hdr(&image).vheap_off.div_ceil(64) as u8,
        last_key: b"zz".to_vec(),
        last_seq: 77,
    };
    let got = r.group_at(&forged);
    assert!(
        is_corruption(&got),
        "forged: group_at(page 1) must be Corruption, got {got:?}"
    );
    let got = r.get(&[forged], b"zz", MAX_SEQ);
    assert!(
        is_corruption(&got),
        "forged: get through a ref to page 1 must be Corruption, got {got:?}"
    );
    for p in [2u32, 3, u32::MAX] {
        let got = r.group(p);
        assert!(
            got.is_err(),
            "forged: group({p}) past the group region must be an error, got {got:?}"
        );
    }
}

// ───────────────────────────── meta (the footer's role) ─────────────────────────────

#[test]
fn meta_must_tile_the_pages() {
    let base = Case::of(&t_mix());
    let mut cases: Vec<(Case, &str)> = Vec::new();
    let mut c = base.clone();
    c.meta.key_pages = 4;
    cases.push((c, "key_pages > group_pages"));
    let mut c = base.clone();
    c.meta.key_pages = 0;
    cases.push((c, "key_pages = 0"));
    let mut c = base.clone();
    c.meta.key_pages = 2;
    cases.push((c, "key_pages more than the walk finds"));
    let mut c = base.clone();
    c.meta.large_pages = 1;
    cases.push((c, "large_pages past the pages"));
    let mut c = base.clone();
    c.meta.group_pages = 2;
    c.meta.large_pages = 1;
    cases.push((c, "group region shortened into the run"));
    let mut c = base.clone();
    c.meta.object_id ^= 1;
    cases.push((c, "wrong object_id"));
    let mut c = base.clone();
    c.meta.nonce ^= 1;
    cases.push((c, "wrong nonce (seed)"));
    // group_pages = 66 × key_pages.
    let mut c = Case::of(&t_inline());
    c.pages.extend((0..65).map(|_| Page::zeroed()));
    c.meta.group_pages = 66;
    cases.push((c, "group_pages = 66 × key_pages"));
    for (c, what) in cases {
        c.expect_corrupt(what);
    }
}

#[test]
fn key_page_trailer() {
    let base = Case::of(&t_two());
    for (at, v, what) in [
        (0xFF0usize, 3u8, "page_no wrong"),
        (0xFF4, 2, "page_type 2"),
        (0xFF5, 1, "codec 1"),
        (0xFF6, 1, "reserved non-zero"),
        (0xFE8, 0x55, "object_id wrong"),
    ] {
        let mut c = base.clone();
        c.patch_key(64, |b, _| b[at] = v);
        c.expect_corrupt(&format!("key page 64: {what}"));
    }
    let mut c = base.clone();
    c.pages[64].bytes_mut()[0x10] ^= 1;
    c.expect_corrupt("key page 64: checksum mismatch");
    // CONT_PREV on key page 0, CONT_NEXT on the last.
    let mut c = base.clone();
    c.patch_key(0, |b, h| put16(b, 0x02, h.flags | CONT_PREV));
    c.expect_corrupt("CONT_PREV on key page 0");
    let mut c = base.clone();
    c.patch_key(64, |b, h| put16(b, 0x02, h.flags | CONT_NEXT));
    c.expect_corrupt("CONT_NEXT on the last key page");
}

// ───────────────────────────── every byte, and the fuzz ─────────────────────────────

/// Open and scan only: the scan reads and verifies every page.
fn read_scan(pages: &[Page], meta: TableMeta) -> Result<(), Error> {
    Reader::open(pages, meta)?.scan().map(|_| ())
}

#[test]
fn every_single_byte_flip_is_corruption() {
    let t = t_mix();
    control(&Case::of(&t), "t_mix");
    for p in 0..t.pages.len() {
        for at in 0..PAGE_SIZE {
            let mut pages = t.pages.clone();
            pages[p].bytes_mut()[at] ^= 1 << (at % 8);
            let got = read_scan(&pages, t.meta);
            assert!(
                is_corruption(&got),
                "fixed t_mix: flip of page {p} byte {at:#05x}: want Corruption, got {got:?}"
            );
        }
    }
    let t = t_large();
    for p in 0..t.pages.len() {
        let step = if p <= t.meta.group_pages as usize {
            3
        } else {
            61
        };
        for at in (0..PAGE_SIZE).step_by(step) {
            let mut pages = t.pages.clone();
            pages[p].bytes_mut()[at] ^= 0x80 >> (at % 8);
            let got = read_scan(&pages, t.meta);
            assert!(
                is_corruption(&got),
                "fixed t_large: flip of page {p} byte {at:#05x}: want Corruption, got {got:?}"
            );
        }
    }
}

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| e.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic".into())
}

#[test]
fn mutated_pages_with_valid_checksums_never_panic() {
    let cases = env_count("GLUON_P3_FUZZ", 300);
    let mut bases = vec![t_mix(), t_inline(), t_large(), t_prefix()];
    for seed in seeds().into_iter().take(1) {
        let m = random_model(seed, Shape::TenantEntityId, 12, 1024, 64, true);
        bases.push(build(&m, 1024, 64, "fuzz random"));
    }
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ 0xF022);
        for case in 0..cases {
            let t = &bases[rng.below(bases.len() as u64) as usize];
            let mut c = Case::of(t);
            let kps = key_page_numbers(t);
            let group_pages = t.meta.group_pages as usize;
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
                c.pages[p].bytes_mut()[at] = v;
                desc.push_str(&format!(" [{at:#05x}]={v:#04x}"));
            }
            if p == key_page {
                reseal_default(c.pages[p].bytes_mut());
            } else {
                c.rehash(key_page);
            }
            let got = catch_unwind(AssertUnwindSafe(|| c.read()));
            if let Err(e) = got {
                panic!(
                    "seed {seed} case {case}: the reader panicked on {desc}: {}",
                    panic_text(e.as_ref())
                );
            }
        }
    }
}
