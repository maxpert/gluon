//! Slice 034 (G1), acceptance 2: parity with the lab oracle (design 04
//! §1.8, "The oracle").
//!
//! - **Accept and reject.** The same bytes go to the lab reader
//!   (`gluon_lab::groups::Reader`, driven as `groups_util::read_all`) and to
//!   G1's parser (driven by the walk of `gluon-storage/tests/g1_util/walk.rs`,
//!   whose page-level steps are all `gluon_storage::page`). Both must accept
//!   or both must reject with `Corruption`, over the builder's output and
//!   over every hostile and mutated page of the lab's `groups_hostile.rs`
//!   and `groups_review.rs` (ported here case by case), every single-byte
//!   flip of the lab's fixtures, and a seeded mutation fuzz. When both
//!   accept, both read the same entries.
//! - **Bytes at `S` = 0.** G1's builder gives the lab builder's bytes for the
//!   same entries, `C`, `O` and `tie_min_fill` (lab `TieMinFill::Always` is
//!   G1's `tie_min_fill` = 0, `AtLeast(p)` is `p`), with `S` = 0, under the
//!   lab's object identity (zero `store_uuid`, `origin_shard` 0).
//! - **Bytes at `S` > 0.** The lab has no rule 5; G1's pages under rule 5
//!   must still be the lab encoder's bytes (`groups_util::encode_key_page`)
//!   for G1's own partition.
//! - **Y1 control.** The space harness of `gluon-storage/tests/g1_space.rs`,
//!   run with the lab builder, lands within its tolerances of P3's K1 (so
//!   those tolerances hold for the oracle), and G1 builds those cells byte
//!   for byte as the lab does.
//! - **Experiment R1** (`#[ignore]`, a report): G1's builder under rule 5,
//!   through P3's cold-read model.
//!
//! The lab's `TableMeta` and `GroupRef` stand in for the footer and index
//! level 0; the walk applies the lab's meta checks itself (`walk::check_meta`),
//! so the meta cases are judged alike. The footer and index rules proper are
//! G3's.
//!
//! Seeds: `GLUON_G1_SEEDS` (default 2) or `GLUON_G1_SEED`; fuzz cases per seed
//! `GLUON_G1_FUZZ` (default 300).

mod groups_util;

#[path = "../../gluon-storage/tests/g1_util/walk.rs"]
mod g1_walk;

#[path = "../../gluon-storage/tests/fmta_util/mod.rs"]
mod fmta_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_lab::groups::TieMinFill;
use gluon_storage::key::{key_hash, tag};
use gluon_storage::page as g1;
use groups_util::*;

// ───────────────────────────── conversions ─────────────────────────────

fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_G1_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    (0..env_count("GLUON_G1_SEEDS", default)).collect()
}

/// The lab's object identity: zero `store_uuid`, `origin_shard` 0.
fn lab_identity(object_id: u64, nonce: u64) -> g1::ObjectIdentity {
    g1::ObjectIdentity {
        store_uuid: [0; 16],
        origin_shard: 0,
        object_id,
        nonce,
    }
}

fn g1_cutoffs(c: &Cutoffs) -> g1::Cutoffs {
    g1::Cutoffs::new(c.inline_max(), c.old_inline_max())
        .unwrap_or_else(|e| panic!("g1 Cutoffs::new: {e}"))
}

fn g1_meta(m: &TableMeta) -> g1_walk::Meta {
    g1_walk::Meta {
        identity: lab_identity(m.object_id, m.nonce),
        cutoffs: g1_cutoffs(&m.cutoffs),
        key_pages: m.key_pages,
        group_pages: m.group_pages,
        large_pages: m.large_pages,
    }
}

fn g1_ref(r: &GroupRef) -> g1::GroupRef {
    g1::GroupRef {
        page: r.page,
        run: r.run,
        front: r.front,
        last_key: r.last_key.clone(),
        last_seq: r.last_seq,
    }
}

fn g1_pages(pages: &[Page]) -> Vec<g1::PageBuf> {
    pages.iter().map(|p| *p.bytes()).collect()
}

fn page_of(b: &[u8; PAGE_SIZE]) -> Page {
    let mut p = Page::zeroed();
    p.bytes_mut().copy_from_slice(b);
    p
}

fn g1_config(c: usize, o: usize, tie: TieMinFill, s: usize, r: usize) -> g1::BuilderConfig {
    let p = match tie {
        TieMinFill::Always => 0,
        TieMinFill::AtLeast(p) => p,
        TieMinFill::Off => panic!("test bug: G1 has no tie setting 'Off'"),
    };
    g1::BuilderConfig {
        inline_max: c,
        old_inline_max: o,
        tie_min_fill: p,
        small_value_max: s,
        run_cap_pages: r,
        lean_pages: false,
        value_layout: g1::ValueLayout::Runs,
    }
}

fn g1_build(m: &Model, c: g1::BuilderConfig, ctx: &str) -> g1::GroupRegion {
    let mut b = g1::GroupBuilder::new(c, lab_identity(OBJECT_ID, NONCE))
        .unwrap_or_else(|e| panic!("{ctx}: g1 new: {e}"));
    for e in m.entries() {
        b.add(&e.key, e.seq, e.kind, &e.value)
            .unwrap_or_else(|err| panic!("{ctx}: g1 add: {err}"));
    }
    b.finish()
        .unwrap_or_else(|e| panic!("{ctx}: g1 finish: {e}"))
}

fn lab_build(m: &Model, c: usize, o: usize, tie: TieMinFill, ctx: &str) -> GroupTable {
    let mut b = GroupBuilder::new(cut(c, o), OBJECT_ID, NONCE).with_tie_min_fill(tie);
    for e in m.entries() {
        b.add(&e.key, e.seq, e.kind, &e.value)
            .unwrap_or_else(|err| panic!("{ctx}: lab add: {err}"));
    }
    b.finish()
        .unwrap_or_else(|e| panic!("{ctx}: lab finish: {e}"))
}

fn kind_code_lab(k: ValueKind) -> u8 {
    k as u8
}

fn kind_code_g1(k: g1::ValueKind) -> u8 {
    k as u8
}

// ───────────────────────────── verdicts ─────────────────────────────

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

    fn patch_key(&mut self, p: usize, f: impl FnOnce(&mut [u8; PAGE_SIZE], &Hdr)) -> &mut Case {
        let b = self.pages[p].bytes_mut();
        let h = hdr(b);
        f(b, &h);
        reseal(b, seed_of(self.meta.object_id, self.meta.nonce));
        self
    }

    fn rehash(&mut self, p: usize) -> &mut Case {
        let h = hdr(self.pages[p].bytes());
        let hashes: Vec<u64> = (0..h.run_pages.min(64))
            .filter_map(|j| self.pages.get(p + 1 + j).map(|x| run_hash(x.bytes())))
            .collect();
        self.patch_key(p, |b, h| {
            for (j, x) in hashes.iter().enumerate() {
                if h.rhash_off + 8 * j + 8 <= PAYLOAD_END {
                    put64(b, h.rhash_off + 8 * j, *x);
                }
            }
        })
    }
}

/// Both readers' verdicts on `c` through `read_all` (open, scan, every group
/// through the fence, gets), or through open and scan only.
fn verdicts(c: &Case, full: bool) -> (Result<(), Error>, Result<(), Error>) {
    let lab = catch_unwind(AssertUnwindSafe(|| {
        if full {
            read_all(&c.pages, c.meta, &c.fence)
        } else {
            Reader::open(&c.pages, c.meta)
                .and_then(|r| r.scan())
                .map(|_| ())
        }
    }))
    .unwrap_or_else(|e| panic!("the lab reader panicked: {:?}", e.downcast_ref::<String>()));
    let pages = g1_pages(&c.pages);
    let meta = g1_meta(&c.meta);
    let refs: Vec<g1::GroupRef> = c.fence.iter().map(g1_ref).collect();
    let g = match catch_unwind(AssertUnwindSafe(|| {
        if full {
            g1_walk::read_all(&pages, meta, &refs)
        } else {
            g1_walk::read_scan(&pages, meta).map(|_| ())
        }
    })) {
        Ok(v) => v,
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            panic!("G1 panicked: {msg}")
        }
    };
    (lab, g)
}

/// The lab's and G1's verdicts on `c` agree: both accept (and read the same
/// entries) or both reject with `Corruption`. Slice FMT-A: G1 may say
/// `UnsupportedVersion` if a page is a newer build's; the lab has no such
/// error.
#[track_caller]
fn same_verdict(c: &Case, full: bool, what: &str) -> bool {
    let (lab, g) = verdicts(c, full);
    match (&lab, &g) {
        (Ok(()), Ok(())) => {
            let a = Reader::open(&c.pages, c.meta).and_then(|r| r.scan());
            let pages = g1_pages(&c.pages);
            let b = g1_walk::read_scan(&pages, g1_meta(&c.meta));
            let (a, b) = match (a, b) {
                (Ok(a), Ok(b)) => (a, b),
                (a, b) => panic!(
                    "{what}: scans disagree: lab {:?}, G1 {:?}",
                    a.map(|v| v.len()),
                    b.map(|v| v.len())
                ),
            };
            assert_eq!(a.len(), b.len(), "{what}: entry counts");
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(
                    x.key == y.key
                        && x.seq == y.seq
                        && x.value == y.value
                        && kind_code_lab(x.kind) == kind_code_g1(y.kind),
                    "{what}: entry {i} differs between the lab and G1"
                );
            }
            true
        }
        (Err(Error::Corruption(_)), Err(Error::Corruption(_))) => false,
        (Err(Error::Corruption(_)), Err(e)) if fmta_util::is_unsupported(e) => {
            let (id, seed) = (c.meta.object_id, seed_of(c.meta.object_id, c.meta.nonce));
            assert!(
                (0..)
                    .zip(&g1_pages(&c.pages))
                    .any(|(p, b)| fmta_util::newer_page(b, p, id, seed, 1)),
                "{what}: G1 says {e:?}, but no page is a newer build's"
            );
            false
        }
        _ => panic!("{what}: verdicts differ: lab {lab:?}, G1 {g:?}"),
    }
}

/// Parity on a case the lab rejects.
#[track_caller]
fn parity_reject(c: &Case, what: &str) {
    let accepted = same_verdict(c, true, what);
    assert!(!accepted, "{what}: test bug: the lab accepts this case");
}

/// Parity on a case the lab accepts.
#[track_caller]
fn parity_accept(c: &Case, what: &str) {
    let accepted = same_verdict(c, true, what);
    assert!(accepted, "{what}: test bug: the lab rejects this case");
}

// ───────────────────────────── the lab's fixtures ─────────────────────────────

fn t_mix() -> GroupTable {
    let mut rng = SimRng::new(1);
    let mut m = Model::default();
    m.put(b"a", 10, Kind::Value, &value_bytes(&mut rng, 100));
    m.put(b"b", 11, Kind::Value, &value_bytes(&mut rng, 1500));
    m.put(b"c", 12, Kind::Tombstone, &[]);
    m.put(b"d", 13, Kind::Value, &value_bytes(&mut rng, 3000));
    m.put(b"e", 14, Kind::Value, &value_bytes(&mut rng, 2000));
    m.put(b"f", 15, Kind::Value, &value_bytes(&mut rng, 50));
    build(&m, 1024, 0, "t_mix")
}

fn t_inline() -> GroupTable {
    let mut rng = SimRng::new(2);
    let mut m = Model::default();
    for k in [b"a", b"b", b"c", b"d", b"e"] {
        m.put(k, 5, Kind::Value, &value_bytes(&mut rng, 100));
    }
    build(&m, 1024, 0, "t_inline")
}

fn t_large() -> GroupTable {
    let mut rng = SimRng::new(3);
    let mut m = Model::default();
    m.put(b"a", 5, Kind::Value, &value_bytes(&mut rng, 10));
    m.put(b"b", 6, Kind::Value, &value_bytes(&mut rng, 65_537));
    build(&m, 1024, 0, "t_large")
}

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
    build(&m, 1024, 0, "t_two")
}

fn t_prefix() -> GroupTable {
    let mut m = Model::default();
    for k in ["prefix/a1", "prefix/a2", "prefix/b3"] {
        m.put(k.as_bytes(), 1, Kind::Value, b"value");
    }
    build(&m, 1024, 0, "t_prefix")
}

// ───────────────────────────── groups_hostile.rs, case by case ─────────────────────────────

/// Every fixed case of the lab's `groups_hostile.rs`, built the same way.
fn hostile_cases() -> Vec<(String, Case, bool)> {
    let mut out: Vec<(String, Case, bool)> = Vec::new();
    let mut push = |what: String, c: Case| out.push((what, c, false));
    for (name, t) in [
        ("t_mix", t_mix()),
        ("t_inline", t_inline()),
        ("t_large", t_large()),
        ("t_two", t_two()),
        ("t_prefix", t_prefix()),
    ] {
        push(format!("control {name}"), Case::of(&t));
    }
    let mix = Case::of(&t_mix());
    for (v, what) in [
        (65u16, "run_pages = 65"),
        (3, "run_pages one more"),
        (1, "run_pages one less"),
        (0, "run_pages 0 with HAS_RUN"),
    ] {
        let mut c = mix.clone();
        c.patch_key(0, |b, _| put16(b, 0x16, v));
        push(what.into(), c);
    }
    let mut c = mix.clone();
    c.patch_key(0, |b, h| put16(b, 0x02, h.flags & !HAS_RUN));
    push("HAS_RUN clear with a kind 4".into(), c);
    let mut c = Case::of(&t_inline());
    c.patch_key(0, |b, h| put16(b, 0x02, h.flags | HAS_RUN));
    push("HAS_RUN set with no kind 4".into(), c);
    for bit in 7..16 {
        let mut c = mix.clone();
        c.patch_key(0, |b, h| put16(b, 0x02, h.flags | (1 << bit)));
        push(format!("flag bit {bit}"), c);
    }
    let mut c = mix.clone();
    c.patch_key(0, |b, h| put32(b, h.rend_off + 4 * 3, 1400));
    push("rend decreasing".into(), c);
    {
        let mut rng = SimRng::new(5);
        let mut m = Model::default();
        m.put(b"a", 1, Kind::Value, &value_bytes(&mut rng, 2));
        m.put(b"b", 2, Kind::Value, &value_bytes(&mut rng, 65_536));
        let base = Case::of(&build(&m, 0, 0, "rend step"));
        push("control rend step".into(), base.clone());
        let mut c = base.clone();
        c.patch_key(0, |b, h| put32(b, h.rend_off, 1));
        push("rend step of 65,537".into(), c);
    }
    let mut c = mix.clone();
    c.patch_key(0, |b, h| put32(b, h.rend_off + 4 * 2, 1600));
    push("rend step on a Tombstone".into(), c);
    let mut c = mix.clone();
    c.patch_key(0, |b, h| put32(b, h.rend_off, 10));
    push("rend step on an inline Value".into(), c);
    let mut c = mix.clone();
    c.patch_key(0, |b, h| put32(b, h.rend_off + 4 * (h.n - 1), u32::MAX));
    push("rend[n-1] = u32::MAX".into(), c);
    for (field, name) in [(0x2Cusize, "rend_off"), (0x2E, "rhash_off")] {
        for delta in [8i32, -8] {
            let mut c = mix.clone();
            c.patch_key(0, |b, _| {
                let v = le16(b, field) as i32 + delta;
                put16(b, field, v as u16)
            });
            push(format!("{name} {delta:+}"), c);
        }
    }
    for field in [0x2Cusize, 0x2E] {
        let mut c = Case::of(&t_inline());
        c.patch_key(0, |b, h| put16(b, field, h.kheap_off as u16));
        push(format!("offset {field:#x} non-zero without HAS_RUN"), c);
    }
    let mut c = mix.clone();
    c.patch_key(0, |b, h| b[h.rhash_off + 8 * h.run_pages] = 1);
    push("non-zero byte between rhash and 0xFE8".into(), c);
    let mut c = mix.clone();
    c.patch_key(0, |b, _| b[PAYLOAD_END - 1] = 0x80);
    push("non-zero byte just before 0xFE8".into(), c);
    let mut c = mix.clone();
    c.patch_key(0, |b, h| b[h.vheap_off + h.vheap_len] = 1);
    push("non-zero byte between the value heap and rhash".into(), c);

    // Kinds agree with lengths: build at one (C, O), read as another.
    {
        let mut rng = SimRng::new(6);
        let mut reread =
            |m: &Model, (bc, bo): (usize, usize), (rc, ro): (usize, usize), what: String| {
                let t = build(m, bc, bo, &what);
                out.push((format!("control {what}"), Case::of(&t), false));
                let mut c = Case::of(&t);
                c.meta.cutoffs = cut(rc, ro);
                out.push((what, c, false));
            };
        for cc in [1usize, 100, 1024, 2047] {
            let mut m = Model::default();
            m.put(b"k", 1, Kind::Value, &value_bytes(&mut rng, cc + 1));
            reread(
                &m,
                (cc + 1, 0),
                (cc, 0),
                format!("inline value of C + 1 = {}", cc + 1),
            );
            let mut m = Model::default();
            m.put(b"k", 1, Kind::Value, &value_bytes(&mut rng, cc));
            reread(
                &m,
                (cc - 1, 0),
                (cc, 0),
                format!("RunValue of C = {cc}, SAME_KEY clear"),
            );
        }
        let mut m = Model::default();
        m.put(b"k", 2, Kind::Value, &value_bytes(&mut rng, 10));
        m.put(b"k", 1, Kind::Value, &value_bytes(&mut rng, 10));
        reread(
            &m,
            (100, 100),
            (100, 0),
            "inline old version with O = 0".into(),
        );
        reread(
            &m,
            (100, 0),
            (100, 100),
            "RunValue of 10 B, SAME_KEY, O = 100".into(),
        );
    }
    let mut push = |what: String, c: Case| out.push((what, c, false));
    for code in [2u8, 5, 6, 7] {
        for entry in [0usize, 1, 2] {
            let mut c = mix.clone();
            c.patch_key(0, |b, _| {
                let at = kinds_at(entry);
                b[at] = (b[at] & !0x07) | code
            });
            push(format!("kind code {code} on entry {entry}"), c);
        }
    }
    let mut c = mix.clone();
    c.patch_key(0, |b, _| b[kinds_at(1)] |= 0x40);
    push("kinds bit 6".into(), c);

    // Large references and directories.
    let large = Case::of(&t_large());
    let mut c = large.clone();
    c.patch_key(0, |b, h| put16(b, h.vend_off, 11));
    push("a 15-byte large slot".into(), c);
    let slot = |b: &[u8], h: &Hdr| h.vheap_off + vend(b, h, 0);
    for (len, what) in [
        (65_536u32, "large len 65,536"),
        (1, "large len 1"),
        (67_108_865, "large len 64 MiB + 1"),
        (u32::MAX, "large len u32::MAX"),
    ] {
        let mut c = large.clone();
        c.patch_key(0, |b, h| {
            let at = slot(&b[..], h);
            put32(b, at + 4, len)
        });
        push(what.into(), c);
    }
    for (first, what) in [
        (1u32, "extent ends past large_pages"),
        (18, "first_page = large_pages"),
        (u32::MAX, "first_page = u32::MAX"),
    ] {
        let mut c = large.clone();
        c.patch_key(0, |b, h| {
            let at = slot(&b[..], h);
            put32(b, at, first)
        });
        push(what.into(), c);
    }
    let mut c = large.clone();
    c.patch_key(0, |b, h| {
        let at = slot(&b[..], h) + 8;
        b[at] ^= 1
    });
    push("large check off by one bit".into(), c);
    let dir = large.meta.group_pages as usize;
    for (page, at) in [(dir + 1, 0usize), (dir + 17, 1), (dir + 17, 4095)] {
        let mut c = large.clone();
        c.pages[page].bytes_mut()[at] ^= 0x10;
        push(format!("segment page {page} byte {at}"), c);
    }
    let mut c = large.clone();
    c.pages[dir].bytes_mut()[0xFF4] = 1;
    reseal_default(c.pages[dir].bytes_mut());
    push("directory page_type 1".into(), c);
    let mut c = large.clone();
    c.pages[dir].bytes_mut()[0] ^= 1;
    reseal_default(c.pages[dir].bytes_mut());
    push("directory entry changed".into(), c);
    let mut c = large.clone();
    c.pages[dir].bytes_mut()[8 * 2] = 1;
    reseal_default(c.pages[dir].bytes_mut());
    push("directory payload past its entries".into(), c);

    // prefix16.
    let prefix = Case::of(&t_prefix());
    for i in [0usize, 6] {
        let mut c = prefix.clone();
        c.patch_key(0, |b, _| b[0x30 + i] ^= 0x01);
        push(format!("prefix16 byte {i} wrong"), c);
    }
    for i in [7usize, 15] {
        let mut c = prefix.clone();
        c.patch_key(0, |b, _| b[0x30 + i] = 0x01);
        push(format!("prefix16 byte {i} non-zero past cp_len"), c);
    }

    // Group position and run pages.
    let mut c = mix.clone();
    c.pages.pop();
    c.meta.group_pages -= 1;
    push("a group whose run passes group_pages".into(), c);
    let mut c = mix.clone();
    c.pages.pop();
    push("table one page short of its meta".into(), c);
    for (page, at) in [(1usize, 0usize), (1, 4095), (2, 100), (2, 2403)] {
        let mut c = mix.clone();
        c.pages[page].bytes_mut()[at] ^= 0x04;
        push(format!("run page {page} byte {at} flipped"), c);
    }
    for at in [2404usize, 4095] {
        let mut c = mix.clone();
        c.pages[2].bytes_mut()[at] = 0x01;
        c.rehash(0);
        push(format!("run padding byte {at} non-zero, rhash matching"), c);
    }
    let mut c = mix.clone();
    c.pages.swap(1, 2);
    push("two run pages of one group swapped".into(), c);
    let mut c = Case::of(&t_two());
    c.pages.swap(1, 65);
    push("run pages of two groups swapped".into(), c);

    // Fence refs: run and front disagree.
    let good = mix.fence[0].clone();
    for d in [1i32, -1] {
        let mut c = mix.clone();
        c.fence[0].run = (good.run as i32 + d) as u8;
        push(format!("fence run {d:+}"), c);
        let mut c = mix.clone();
        c.fence[0].front = (good.front as i32 + d) as u8;
        push(format!("fence front {d:+}"), c);
    }

    // Meta (the footer's stand-in).
    for (f, what) in [
        (0usize, "key_pages > group_pages"),
        (1, "key_pages = 0"),
        (2, "key_pages more than the walk finds"),
        (3, "large_pages past the pages"),
        (4, "group region shortened into the run"),
        (5, "wrong object_id"),
        (6, "wrong nonce"),
    ] {
        let mut c = mix.clone();
        match f {
            0 => c.meta.key_pages = 4,
            1 => c.meta.key_pages = 0,
            2 => c.meta.key_pages = 2,
            3 => c.meta.large_pages = 1,
            4 => {
                c.meta.group_pages = 2;
                c.meta.large_pages = 1;
            }
            5 => c.meta.object_id ^= 1,
            _ => c.meta.nonce ^= 1,
        }
        push(what.into(), c);
    }
    let mut c = Case::of(&t_inline());
    c.pages.extend((0..65).map(|_| Page::zeroed()));
    c.meta.group_pages = 66;
    push("group_pages = 66 x key_pages".into(), c);

    // Trailers and continuity.
    let two = Case::of(&t_two());
    for (at, v, what) in [
        (0xFF0usize, 3u8, "page_no wrong"),
        (0xFF4, 2, "page_type 2"),
        (0xFF5, 1, "codec 1"),
        (0xFF6, 1, "reserved non-zero"),
        (0xFE8, 0x55, "object_id wrong"),
    ] {
        let mut c = two.clone();
        c.patch_key(64, |b, _| b[at] = v);
        push(format!("key page 64: {what}"), c);
    }
    let mut c = two.clone();
    c.pages[64].bytes_mut()[0x10] ^= 1;
    push("key page 64: checksum mismatch".into(), c);
    let mut c = two.clone();
    c.patch_key(0, |b, h| put16(b, 0x02, h.flags | CONT_PREV));
    push("CONT_PREV on key page 0".into(), c);
    let mut c = two.clone();
    c.patch_key(64, |b, h| put16(b, 0x02, h.flags | CONT_NEXT));
    push("CONT_NEXT on the last key page".into(), c);
    out
}

#[test]
fn parity_on_every_groups_hostile_case() {
    let mut rejected = 0;
    for (what, c, _) in hostile_cases() {
        if !same_verdict(&c, true, &what) {
            rejected += 1;
        } else {
            assert!(
                what.starts_with("control"),
                "{what}: test bug: the lab accepts a hostile case"
            );
        }
    }
    assert!(rejected > 80, "test bug: only {rejected} rejected cases");
}

#[test]
fn parity_on_the_forged_key_page_image() {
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
    parity_accept(&Case::of(&t), "forged: the table");
    let lab = Reader::open(&t.pages, t.meta).expect("lab open");
    let pages = g1_pages(&t.pages);
    let w = g1_walk::Walk::open(&pages, g1_meta(&t.meta)).expect("G1 open");
    let forged = GroupRef {
        page: 1,
        run: 0,
        front: hdr(&image).vheap_off.div_ceil(64) as u8,
        last_key: b"zz".to_vec(),
        last_seq: 77,
    };
    assert!(
        is_corruption(&lab.group(1)) && is_corruption(&w.group(1)),
        "group(1)"
    );
    assert!(
        is_corruption(&lab.group_at(&forged)) && is_corruption(&w.group_at(&g1_ref(&forged))),
        "group_at(forged)"
    );
    assert!(
        is_corruption(&lab.get(std::slice::from_ref(&forged), b"zz", MAX_SEQ))
            && is_corruption(&w.get(&[g1_ref(&forged)], b"zz", MAX_SEQ)),
        "get through forged"
    );
}

// ───────────────────────────── groups_review.rs, case by case ─────────────────────────────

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

/// The review's inline-only encoder with overrides (`groups_review.rs`).
fn encode_at(spec: &Spec, page_no: u32) -> [u8; PAGE_SIZE] {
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
    put64(&mut b, 0xFE8, OBJECT_ID);
    put32(&mut b, 0xFF0, page_no);
    b[0xFF4] = 1;
    reseal_default(&mut b);
    b
}

fn one_page(b: &[u8; PAGE_SIZE], spec: &Spec) -> Case {
    let (last_key, last_seq) = {
        let (k, s, _) = spec.entries.last().unwrap();
        (k.clone(), *s)
    };
    Case {
        pages: vec![page_of(b)],
        meta: TableMeta {
            object_id: OBJECT_ID,
            nonce: NONCE,
            cutoffs: cut(1024, 0),
            key_pages: 1,
            group_pages: 1,
            large_pages: 0,
        },
        fence: vec![GroupRef {
            page: 0,
            run: 0,
            front: hdr(b).vheap_off.div_ceil(64) as u8,
            last_key,
            last_seq,
        }],
    }
}

fn two_pages(first: &Spec, second: &Spec, cont_next: bool) -> Case {
    let mut b0 = encode_at(first, 0);
    if cont_next {
        let f = hdr(&b0).flags;
        put16(&mut b0, 0x02, f | CONT_NEXT);
        reseal_default(&mut b0);
    }
    let b1 = encode_at(second, 1);
    let r = |b: &[u8; PAGE_SIZE], p: u32, s: &Spec| {
        let (k, q, _) = s.entries.last().unwrap();
        GroupRef {
            page: p,
            run: 0,
            front: hdr(b).vheap_off.div_ceil(64) as u8,
            last_key: k.clone(),
            last_seq: *q,
        }
    };
    Case {
        fence: vec![r(&b0, 0, first), r(&b1, 1, second)],
        pages: vec![page_of(&b0), page_of(&b1)],
        meta: TableMeta {
            object_id: OBJECT_ID,
            nonce: NONCE,
            cutoffs: cut(1024, 0),
            key_pages: 2,
            group_pages: 2,
            large_pages: 0,
        },
    }
}

/// Every fixed case of the lab's `groups_review.rs` that judges pages.
fn review_cases() -> Vec<(String, Case)> {
    let mut out = Vec::new();
    let abc = three([b"alpha", b"bravo", b"charlie"], [10, 12, 14]);
    out.push((
        "control abc".to_string(),
        one_page(&encode_at(&abc, 0), &abc),
    ));
    let mut b = encode_at(&abc, 0);
    b[0x09] = 1;
    reseal_default(&mut b);
    out.push(("ilevel 1".into(), one_page(&b, &abc)));
    let mut b = encode_at(&abc, 0);
    put32(&mut b, 0x28, 7);
    reseal_default(&mut b);
    out.push(("aux 7".into(), one_page(&b, &abc)));
    for w in [2usize, 8] {
        let mut s = abc.clone();
        s.seq_w = Some(w);
        out.push((format!("seq_w {w}"), one_page(&encode_at(&s, 0), &abc)));
    }
    let k = three([b"k1", b"k2", b"k3"], [10, 12, 14]);
    let mut b = encode_at(&k, 0);
    let stored = ((u32::from_be_bytes([b'1', 0x01, 0, 0]) ^ 0x8000_0000) as i32).to_le_bytes();
    b[0x80..0x84].copy_from_slice(&stored);
    reseal_default(&mut b);
    out.push(("head byte past the valid count".into(), one_page(&b, &k)));
    let k7 = three([b"k1111111", b"k2222222", b"k3333333"], [10, 12, 14]);
    let mut b = encode_at(&k7, 0);
    let stored = ((u32::from_be_bytes([b'2', b'2', b'2', 0]) ^ 0x8000_0000) as i32).to_le_bytes();
    b[0x84..0x88].copy_from_slice(&stored);
    b[0x80 + 0x70 + 1] = 1 << 3;
    b[0x80 + 0x40 + 1] = tag(key_hash(b"k222222"));
    reseal_default(&mut b);
    out.push(("3 valid head bytes and a suffix".into(), one_page(&b, &k7)));
    let mut b = encode_at(&abc, 0);
    b[0x80 + 0x40 + 1] ^= 0x01;
    reseal_default(&mut b);
    out.push(("tag off by one bit".into(), one_page(&b, &abc)));
    let keyed = three([b"alpha-key", b"bravo-key", b"charlie-key"], [10, 12, 14]);
    let mut s = keyed.clone();
    s.kheap_extra = 1;
    out.push((
        "unclaimed key-heap byte".into(),
        one_page(&encode_at(&s, 0), &keyed),
    ));
    let mut s = abc.clone();
    s.vheap_extra = 1;
    out.push((
        "unclaimed value-heap byte".into(),
        one_page(&encode_at(&s, 0), &abc),
    ));
    let mut s = abc.clone();
    s.seq_base = Some(9);
    out.push((
        "seq_base below every seq".into(),
        one_page(&encode_at(&s, 0), &abc),
    ));
    let mut s = abc.clone();
    s.seq_max = Some(15);
    out.push((
        "seq_max above every seq".into(),
        one_page(&encode_at(&s, 0), &abc),
    ));
    let pa = three([b"pa1", b"pa2", b"pa3"], [10, 12, 14]);
    for cp in [1usize, 0] {
        let mut s = pa.clone();
        s.cp = Some(cp);
        out.push((
            format!("cp_len {cp} where 2 is shared"),
            one_page(&encode_at(&s, 0), &pa),
        ));
    }
    // §1.9's case the lab had no fixed test for: a non-zero kinds byte in
    // an unused lane.
    let mut b = encode_at(&abc, 0);
    b[kinds_at(5)] = 0x04;
    reseal_default(&mut b);
    out.push((
        "non-zero kinds byte in an unused lane".into(),
        one_page(&b, &abc),
    ));

    // Across pages.
    let first = abc.clone();
    let second = three([b"echo", b"foxtrot", b"golf"], [20, 21, 22]);
    out.push((
        "control two pages".into(),
        two_pages(&first, &second, false),
    ));
    // The lab's pages (groups_review.rs,
    // `check_entries_stay_in_order_across_key_pages`): page 0 ends at
    // "delta" and page 1 starts at "charlie2", below it.
    let lab_first = three([b"bravo", b"charlie", b"delta"], [10, 12, 14]);
    let behind = three([b"charlie2", b"foxtrot", b"golf"], [20, 21, 22]);
    out.push((
        "page 1 starts before page 0 ends".into(),
        two_pages(&lab_first, &behind, false),
    ));
    out.push((
        "CONT_NEXT without CONT_PREV".into(),
        two_pages(&first, &second, true),
    ));
    let mut c = two_pages(&first, &second, false);
    c.fence[0].last_seq += 1;
    out.push(("ref last_seq + 1".into(), c));
    let mut c = two_pages(&first, &second, false);
    c.fence[1].last_key = b"golfz".to_vec();
    out.push(("ref last_key changed".into(), c));

    // A consistent group of 65 run pages, and its 64-page control.
    for (lens, what) in [
        (vec![65_536usize; 4], "control a 64-page run"),
        (vec![65_536, 65_536, 65_536, 65_536, 2000], "a 65-page run"),
    ] {
        out.push((what.to_string(), two_groups(&lens)));
    }

    // Large segment padding with matching hashes.
    let mut rng = SimRng::new(70);
    let mut m = Model::default();
    m.put(b"big", 9, Kind::Value, &value_bytes(&mut rng, 70_000));
    let t = build(&m, 1024, 0, "one large value");
    out.push(("control one large value".into(), Case::of(&t)));
    let mut c = Case::of(&t);
    let dir = t.meta.group_pages as usize;
    c.pages[dir + 18].bytes_mut()[4095] = 0x5A;
    let mut padded = Vec::new();
    for page in &c.pages[dir + 17..=dir + 18] {
        padded.extend_from_slice(page.bytes());
    }
    put64(c.pages[dir].bytes_mut(), 8, xxh3(&padded, SEED_FILE));
    let check = xxh3(&c.pages[dir].bytes()[..16], SEED_FILE);
    reseal_default(c.pages[dir].bytes_mut());
    c.patch_key(0, |b, h| put64(b, h.vheap_off + 8, check));
    out.push(("segment padding set, hashes recomputed".into(), c));
    out
}

fn two_groups(lens: &[usize]) -> Case {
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
    let seed = seed_of(OBJECT_ID, NONCE);
    let (kp0, run) = encode_key_page(&es, false, 0, OBJECT_ID, seed);
    let run_pages = run.len().div_ceil(PAGE_SIZE);
    let mut pages = vec![page_of(&kp0)];
    for ch in run.chunks(PAGE_SIZE) {
        let mut pg = [0u8; PAGE_SIZE];
        pg[..ch.len()].copy_from_slice(ch);
        pages.push(page_of(&pg));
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
    let (kp1, _) = encode_key_page(&z, false, p1, OBJECT_ID, seed);
    pages.push(page_of(&kp1));
    let last = es.last().unwrap();
    Case {
        meta: TableMeta {
            object_id: OBJECT_ID,
            nonce: NONCE,
            cutoffs: cut(1024, 0),
            key_pages: 2,
            group_pages: pages.len() as u32,
            large_pages: 0,
        },
        fence: vec![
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
        ],
        pages,
    }
}

#[test]
fn parity_on_every_groups_review_case() {
    for (what, c) in review_cases() {
        if what.starts_with("control") {
            parity_accept(&c, &what);
        } else {
            parity_reject(&c, &what);
        }
    }
}

#[test]
fn parity_on_get_after_cont_next() {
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
    let t = build(&m, 1024, 1024, "120 versions");
    let lab = Reader::open(&t.pages, t.meta).expect("lab open");
    let pages = g1_pages(&t.pages);
    let w = g1_walk::Walk::open(&pages, g1_meta(&t.meta)).expect("G1 open");
    let refs: Vec<g1::GroupRef> = t.fence.iter().map(g1_ref).collect();
    for snap in [1000u64, 1050, 1119, MAX_SEQ] {
        let a = lab
            .get(&t.fence, b"hot-key", snap)
            .map(|g| g.map(|e| e.seq));
        let b = w.get(&refs, b"hot-key", snap).map(|g| g.map(|e| e.seq));
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "get at {snap}: lab and G1 disagree"
        );
    }
    let mut fence = t.fence.clone();
    fence.remove(1);
    let mut refs2 = refs.clone();
    refs2.remove(1);
    let a = lab.get(&fence, b"hot-key", 1000);
    let b = w.get(&refs2, b"hot-key", 1000);
    assert!(
        is_corruption(&a) && is_corruption(&b),
        "a missing ref after CONT_NEXT: lab {:?}, G1 {:?}",
        a.map(|_| ()),
        b.map(|_| ())
    );
}

// ───────────────────────────── every byte, and the fuzz ─────────────────────────────

#[test]
fn parity_on_every_single_byte_flip() {
    for (t, step_group, step_large) in [(t_mix(), 1usize, 1usize), (t_large(), 3, 61)] {
        let base = Case::of(&t);
        for p in 0..base.pages.len() {
            let step = if p < base.meta.group_pages as usize {
                step_group
            } else {
                step_large
            };
            for at in (0..PAGE_SIZE).step_by(step) {
                let mut c = base.clone();
                c.pages[p].bytes_mut()[at] ^= 1 << (at % 8);
                same_verdict(&c, false, &format!("flip page {p} byte {at:#05x}"));
            }
        }
    }
}

#[test]
fn parity_on_mutated_pages_with_valid_checksums() {
    let cases = env_count("GLUON_G1_FUZZ", 300);
    let mut bases = vec![t_mix(), t_inline(), t_large(), t_prefix()];
    let m = random_model(0, Shape::TenantEntityId, 12, 1024, 64, true);
    bases.push(build(&m, 1024, 64, "fuzz random"));
    let mut accepted = 0;
    for seed in seeds(2) {
        let mut rng = SimRng::new(seed ^ 0xF034);
        for case in 0..cases {
            let t = &bases[rng.below(bases.len() as u64) as usize];
            let mut c = Case::of(t);
            let kps = key_page_numbers(t);
            let p = rng.below(u64::from(t.meta.group_pages)) as usize;
            let key_page = *kps.iter().rev().find(|&&k| k as usize <= p).unwrap() as usize;
            let mut desc = format!("seed {seed} case {case}: page {p}");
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
            accepted += usize::from(same_verdict(&c, true, &desc));
        }
    }
    println!("mutation parity: {accepted} accepted by both");
}

// ───────────────────────────── builder bytes ─────────────────────────────

/// Asserts G1's region equals the lab's table: pages, counts, refs.
#[track_caller]
fn assert_same_bytes(g: &g1::GroupRegion, t: &GroupTable, ctx: &str) {
    assert_eq!(
        (g.key_pages, g.group_pages, g.large_pages),
        (t.meta.key_pages, t.meta.group_pages, t.meta.large_pages),
        "{ctx}: (key_pages, group_pages, large_pages)"
    );
    assert_eq!(g.pages.len(), t.pages.len(), "{ctx}: page count");
    let keys = key_page_numbers(t);
    for (p, (a, b)) in g.pages.iter().zip(&t.pages).enumerate() {
        let d = if keys.contains(&(p as u32)) {
            diff_key_page(a, b.bytes())
        } else {
            diff_raw(a, b.bytes())
        };
        if let Some(d) = d {
            panic!("{ctx}: page {p}: {d}");
        }
    }
    let refs: Vec<g1::GroupRef> = t.fence.iter().map(g1_ref).collect();
    assert_eq!(g.refs, refs, "{ctx}: refs");
}

#[test]
fn builder_bytes_equal_the_lab_at_s_0() {
    let ties = [
        TieMinFill::Always,
        TieMinFill::AtLeast(50),
        TieMinFill::AtLeast(75),
        TieMinFill::AtLeast(100),
    ];
    let mut grid = cutoff_grid();
    grid.extend([(1, 0), (1, 1)]);
    for seed in seeds(2) {
        for shape in SHAPES {
            for &(c, o) in &grid {
                let m = random_model(seed, shape, 30, c, o, true);
                for tie in ties {
                    let ctx = format!("seed {seed} {shape:?} (C, O) = ({c}, {o}) {tie:?}");
                    let t = lab_build(&m, c, o, tie, &ctx);
                    for r in [1usize, 2, 64] {
                        let g = g1_build(&m, g1_config(c, o, tie, 0, r), &ctx);
                        assert_same_bytes(&g, &t, &format!("{ctx} R={r}"));
                    }
                }
            }
        }
    }
}

/// Shape-3 keys with `per` ids per entity.
fn entity_model(per: u64, entities: u64, len: usize) -> Model {
    let mut rng = SimRng::new(per * 1000 + len as u64);
    let mut m = Model::default();
    let mut seq = 1;
    for e in 0..entities {
        for j in 0..per {
            let k = format!("tenant{:03}:entity{e:05}:{:08}", e / 64, 3 * j);
            seq += 1;
            m.put(k.as_bytes(), seq, Kind::Value, &value_bytes(&mut rng, len));
        }
    }
    m
}

#[test]
fn builder_bytes_equal_the_lab_on_tie_rule_data() {
    // The lab's tie sweep (groups_review.rs) and P3's round-2 cases.
    for (per, len, c) in [
        (16u64, 1536usize, 1024usize),
        (47, 1536, 1024),
        (24, 4500, 1024),
        (16, 100, 0),
        (20, 30, 1024),
        (150, 4500, 1024),
        (200, 30, 1024),
        (140, 0, 1024),
        (40, 4500, 0),
        (4, 100, 0),
        (64, 100, 0),
    ] {
        let m = entity_model(per, 8, len);
        for tie in [
            TieMinFill::Always,
            TieMinFill::AtLeast(50),
            TieMinFill::AtLeast(75),
            TieMinFill::AtLeast(100),
        ] {
            let ctx = format!("{per}/entity {len} B C={c} {tie:?}");
            let t = lab_build(&m, c, 0, tie, &ctx);
            let g = g1_build(&m, g1_config(c, 0, tie, 0, 2), &ctx);
            assert_same_bytes(&g, &t, &ctx);
        }
    }
}

#[test]
fn builder_bytes_equal_the_lab_on_edge_keys_and_versions() {
    let mut rng = SimRng::new(0xED6E);
    let mut keys: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x00, 0x00],
        vec![0x7F],
        vec![0x80],
        vec![0xFF],
        vec![0xFF; 4],
        vec![0xFF; 5],
        vec![0xFF; 16],
        vec![0xFF; 1024],
        b"shared/prefix/".to_vec(),
        b"shared/prefix/abcde".to_vec(),
    ];
    keys.sort();
    for (c, o) in [(0usize, 0usize), (1, 1), (512, 0), (1024, 1024), (2048, 0)] {
        let lens = [
            0usize,
            1,
            c,
            c + 1,
            2048,
            2049,
            4095,
            4096,
            4097,
            65_536,
            65_537,
        ];
        let mut m = Model::default();
        let mut seq = 10_000;
        for (i, k) in keys.iter().enumerate() {
            seq += 10;
            m.put(
                k,
                seq,
                Kind::Value,
                &value_bytes(&mut rng, lens[(i * 7 + 3) % lens.len()]),
            );
            seq += 10;
            m.put(
                k,
                seq,
                Kind::Value,
                &value_bytes(&mut rng, lens[i % lens.len()]),
            );
        }
        for v in 0..300u64 {
            m.put(
                b"hot",
                1 + v,
                Kind::Value,
                &value_bytes(&mut rng, (v as usize * 37) % 900),
            );
        }
        let ctx = format!("edge keys (C, O) = ({c}, {o})");
        let t = lab_build(&m, c, o, TieMinFill::AtLeast(75), &ctx);
        let g = g1_build(&m, g1_config(c, o, TieMinFill::AtLeast(75), 0, 2), &ctx);
        assert_same_bytes(&g, &t, &ctx);
    }
}

#[test]
fn builder_bytes_at_s_positive_are_the_lab_encoders_for_g1s_partition() {
    // Rule 5 is G1's own; for whatever partition G1 makes, each key page and
    // its run must be the lab encoder's bytes for those entries.
    for (len, s, r) in [
        (16usize, 128usize, 1usize),
        (64, 128, 2),
        (100, 128, 2),
        (100, 4096, 5),
        (128, 128, 2),
        (300, 4096, 1),
    ] {
        let mut rng = SimRng::new(len as u64 * 31 + r as u64);
        let mut m = Model::default();
        for i in 0..500u64 {
            let k = value_bytes(&mut rng, 16);
            let l = if i % 50 == 49 { 200 } else { len };
            m.put(&k, 1 + i, Kind::Value, &value_bytes(&mut rng, l));
        }
        let ctx = format!("{len} B (S, R) = ({s}, {r})");
        let g = g1_build(&m, g1_config(0, 0, TieMinFill::AtLeast(75), s, r), &ctx);
        let es = oracle_entries(&m, 0, 0);
        let seed = seed_of(OBJECT_ID, NONCE);
        let mut i = 0usize;
        let mut p = 0usize;
        let mut k = 0usize;
        while p < g.group_pages as usize {
            let n = hdr(&g.pages[p]).n;
            assert!(n >= 1 && i + n <= es.len(), "{ctx}: key page {p}: n = {n}");
            let cont_next = i + n < es.len() && es[i + n].same_key;
            let (want, run) = encode_key_page(&es[i..i + n], cont_next, p as u32, OBJECT_ID, seed);
            if let Some(d) = diff_key_page(&g.pages[p], &want) {
                panic!("{ctx}: key page {k} at {p}: {d}");
            }
            for (j, ch) in run.chunks(PAGE_SIZE).enumerate() {
                let mut pg = [0u8; PAGE_SIZE];
                pg[..ch.len()].copy_from_slice(ch);
                assert_eq!(
                    g.pages[p + 1 + j],
                    pg,
                    "{ctx}: run page {j} of key page {k}"
                );
            }
            i += n;
            p += 1 + run.len().div_ceil(PAGE_SIZE);
            k += 1;
        }
        assert_eq!(i, es.len(), "{ctx}: every entry placed");
    }
}

// ───────────────────────────── Y1 control ─────────────────────────────

/// P3's K1 (C = 0 column) for the cells the control checks: value length,
/// shape (0 random16, 1 sequential16, 2 tenant30 with `per`), per, share.
const K1_C0: [(usize, u8, u64, f64); 27] = [
    (16, 0, 0, 57.0),
    (16, 1, 0, 71.9),
    (16, 2, 183, 102.8),
    (64, 0, 0, 71.3),
    (64, 1, 0, 88.8),
    (64, 2, 90, 103.3),
    (100, 0, 0, 82.1),
    (100, 1, 0, 85.0),
    (100, 2, 65, 94.5),
    (256, 0, 0, 95.5),
    (256, 1, 0, 97.4),
    (256, 2, 30, 101.1),
    (512, 0, 0, 97.1),
    (512, 1, 0, 98.6),
    (512, 2, 16, 100.4),
    (1100, 0, 0, 97.7),
    (1100, 1, 0, 98.3),
    (1100, 2, 8, 100.3),
    (1536, 0, 0, 98.4),
    (1536, 1, 0, 99.4),
    (1536, 2, 6, 99.7),
    (4500, 0, 0, 98.4),
    (4500, 1, 0, 98.4),
    (4500, 2, 2, 98.7),
    (8000, 0, 0, 97.8),
    (8000, 1, 0, 97.8),
    (8000, 2, 2, 98.0),
];

/// The tolerances of `gluon-storage/tests/g1_space.rs`.
const TOL_SHAPED: f64 = 1.0;
const TOL_RANDOM: f64 = 4.0;

fn y1_keys(shape: u8, per: u64, n: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(seed);
    let mut keys: Vec<Vec<u8>> = match shape {
        0 => {
            let mut k = Vec::with_capacity(n + n / 64);
            while k.len() < n {
                let mut v = Vec::with_capacity(16);
                for _ in 0..2 {
                    v.extend_from_slice(&rng.next_u64().to_be_bytes());
                }
                k.push(v);
                if k.len() == n {
                    k.sort_unstable();
                    k.dedup();
                }
            }
            k
        }
        1 => (0..n as u64)
            .map(|i| {
                let mut k = (2 * (1000 + i)).to_be_bytes().to_vec();
                k.extend([0u8; 8]);
                k
            })
            .collect(),
        _ => {
            let mut k = Vec::with_capacity(n);
            'outer: for t in 0..16u64 {
                for e in 0..1000u64 {
                    for j in 0..per {
                        if k.len() == n {
                            break 'outer;
                        }
                        k.push(format!("tenant{t:03}:entity{e:05}:{:08}", 3 * j).into_bytes());
                    }
                }
            }
            k
        }
    };
    keys.sort_unstable();
    keys
}

fn y1_model(len: usize, shape: u8, per: u64, mib: u64) -> Model {
    let key_len = if shape == 2 { 30 } else { 16 };
    let n = (mib << 20).div_ceil((key_len + len) as u64) as usize;
    let keys = y1_keys(shape, per, n, 0x000B_0000 + len as u64);
    let mut m = Model::default();
    for (i, k) in keys.iter().enumerate() {
        m.put(k, 1_000_000 + i as u64, Kind::Value, &vec![0x5A; len]);
    }
    m
}

/// P3's K1 `GB1`-style column, in the order of [`K1_C0`].
const K1_GB1: [f64; 27] = [
    78.9, 90.9, 102.8, 87.9, 93.7, 103.3, 90.6, 90.6, 103.1, 93.0, 93.0, 97.8, 90.2, 90.2, 92.6,
    81.7, 81.7, 82.8, 75.8, 75.8, 76.5, 54.8, 54.9, 55.0, 97.4, 97.4, 97.6,
];

/// Y1 cell size of the control (that of `g1_space.rs`'s default run), MiB;
/// `GLUON_Y1_CONTROL_MIB` changes it (128 is P3's).
fn y1_cell_mib() -> u64 {
    env_count("GLUON_Y1_CONTROL_MIB", 2)
}

/// `(GB1-style share, C = 0 share)` of a Y1 cell, with the lab builder.
fn y1_lab_shares(len: usize, shape: u8, per: u64, mib: u64) -> (f64, f64) {
    let m = y1_model(len, shape, per, mib);
    let useful: usize = m
        .entries()
        .iter()
        .map(|e| e.key.len() + e.value.len())
        .sum();
    let t = lab_build(&m, 0, 0, TieMinFill::AtLeast(75), "y1 C=0");
    // P3's order of operations (`100 x (useful / stored)`), so that shares
    // on a .x5 boundary print as P3's did.
    let c0 = 100.0
        * (useful as f64 / ((t.meta.group_pages + t.meta.large_pages) as usize * PAGE_SIZE) as f64);
    let overflow = len > 2048;
    let mut base = Model::default();
    for e in m.entries() {
        let v = if overflow {
            vec![0x5A; 16]
        } else {
            e.value.clone()
        };
        base.put(&e.key, e.seq, e.kind, &v);
    }
    let b = lab_build(&base, 2048, 0, TieMinFill::Always, "y1 GB1-style");
    let ovf = if overflow {
        m.len() * len.div_ceil(PAGE_SIZE)
    } else {
        0
    };
    let gb1 = 100.0
        * (useful as f64
            / ((b.meta.group_pages as usize + b.meta.large_pages as usize + ovf) * PAGE_SIZE)
                as f64);
    (gb1, c0)
}

#[test]
fn y1_control_the_harness_reproduces_k1_with_the_lab_builder() {
    let mut bad = Vec::new();
    for (i, (len, shape, per, k1)) in K1_C0.into_iter().enumerate() {
        let (gb1, c0) = y1_lab_shares(len, shape, per, y1_cell_mib());
        let tol = if shape == 0 { TOL_RANDOM } else { TOL_SHAPED };
        let k1_gb1 = K1_GB1[i];
        println!(
            "Y1 control {len} B shape {shape}: GB1-style {gb1:.2}% (K1 {k1_gb1}%), C=0 {c0:.2}% (K1 {k1}%)"
        );
        // At P3's 128 MiB the shares must be K1's to its printed precision.
        // (0.051, not 0.05: P3.md prints 88.8% for 64 B sequential16 at
        // C = 0, where P3-raw.txt has 134,217,760 / 151,060,480 = 88.850%.)
        let exact =
            y1_cell_mib() == 128 && ((gb1 - k1_gb1).abs() > 0.051 || (c0 - k1).abs() > 0.051);
        if exact || (c0 - k1).abs() > tol || (gb1 - k1_gb1).abs() > tol {
            bad.push(format!(
                "{len} B shape {shape}: GB1-style {gb1:.2}% vs {k1_gb1}%, C=0 {c0:.2}% vs {k1}% (tolerance {tol})"
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "Y1 control off K1 with the lab builder:\n{}",
        bad.join("\n")
    );
}

#[test]
fn y1_cells_g1_builds_the_labs_bytes() {
    for (len, shape, per, _) in K1_C0 {
        let m = y1_model(len, shape, per, 1);
        let ctx = format!("Y1 {len} B shape {shape}");
        let t = lab_build(&m, 0, 0, TieMinFill::AtLeast(75), &ctx);
        let g = g1_build(&m, g1_config(0, 0, TieMinFill::AtLeast(75), 0, 2), &ctx);
        assert_same_bytes(&g, &t, &ctx);
    }
}

// ───────────────────────────── experiment R1 (report) ─────────────────────────────

/// G1's region as a lab table, so P3's cold-read model can replay it.
fn as_lab_table(g: &g1::GroupRegion, c: usize, o: usize) -> GroupTable {
    GroupTable {
        pages: g.pages.iter().map(page_of).collect(),
        meta: TableMeta {
            object_id: OBJECT_ID,
            nonce: NONCE,
            cutoffs: cut(c, o),
            key_pages: g.key_pages,
            group_pages: g.group_pages,
            large_pages: g.large_pages,
        },
        fence: g
            .refs
            .iter()
            .map(|r| GroupRef {
                page: r.page,
                run: r.run,
                front: r.front,
                last_key: r.last_key.clone(),
                last_seq: r.last_seq,
            })
            .collect(),
    }
}

/// Experiment R1 (design 04 §8): values 16, 64, 100, 128, 256 and 512 B;
/// key shapes 1 to 3; `R` in {1, 2, 5}; `S` in {0, 128, 256, 512}; at
/// `C` = 0, `O` = 0, tie 75. Reports the useful share, entries per key page,
/// key-page bytes over logical bytes, and reads per hit (steady state, the
/// second half of uniform cold gets, key share 100%) at budgets of 2%, 5%
/// and 10% of the logical bytes through P3's `ColdReadModel` at device gap
/// `g = R - 1` (the device whose calibration gave `R`). Cells of
/// `GLUON_R1_MIB` MiB (default 16), `GLUON_R1_GETS` gets (default 20,000).
#[test]
#[ignore = "measurement (R1): run with approval, on a RAM disk"]
fn r1_report() {
    let mib = env_count("GLUON_R1_MIB", 16);
    let gets = env_count("GLUON_R1_GETS", 20_000);
    println!(
        "| value B | shape | R | S | entries | useful | entries / key page | key-page B / logical | rph 2% | rph 5% | rph 10% |"
    );
    println!("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for len in [16usize, 64, 100, 128, 256, 512] {
        for (shape, per) in [(0u8, 0u64), (1, 0), (2, 16)] {
            let m = y1_model(len, shape, per, mib);
            let keys: Vec<Vec<u8>> = m.0.keys().cloned().collect();
            let useful: usize = m
                .entries()
                .iter()
                .map(|e| e.key.len() + e.value.len())
                .sum();
            for r in [1usize, 2, 5] {
                for s in [0usize, 128, 256, 512] {
                    let g = g1_build(&m, g1_config(0, 0, TieMinFill::AtLeast(75), s, r), "r1");
                    let t = as_lab_table(&g, 0, 0);
                    let stored = (g.group_pages + g.large_pages) as usize * PAGE_SIZE;
                    let mut rph = Vec::new();
                    for pct in [2usize, 5, 10] {
                        let budget = useful * pct / 100 / PAGE_SIZE;
                        let cfg = CacheConfig::for_device_gap(budget, budget, r as u32 - 1);
                        let mut model = ColdReadModel::new(&t, cfg).expect("model");
                        let mut rng = SimRng::new(0x0001_0001 + pct as u64);
                        let (mut reads, mut hits) = (0u64, 0u64);
                        for i in 0..gets {
                            let k = &keys[rng.below(keys.len() as u64) as usize];
                            let cost = model.get(k).expect("model get");
                            if i >= gets / 2 {
                                reads += u64::from(cost.reads);
                                hits += u64::from(cost.found);
                            }
                        }
                        rph.push(reads as f64 / hits.max(1) as f64);
                    }
                    println!(
                        "| {len} | {shape} | {r} | {s} | {} | {:.1}% | {:.1} | {:.1}% | {:.2} | {:.2} | {:.2} |",
                        keys.len(),
                        100.0 * useful as f64 / stored as f64,
                        keys.len() as f64 / f64::from(g.key_pages),
                        100.0 * (g.key_pages as usize * PAGE_SIZE) as f64 / useful as f64,
                        rph[0],
                        rph[1],
                        rph[2]
                    );
                }
            }
        }
    }
}
