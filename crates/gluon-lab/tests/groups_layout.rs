//! The bytes of key pages, run pages and large values.
//!
//! - **Byte for byte against the oracle** (`groups_util`): every key page,
//!   run page and large page, the meta and the fence, over random and fixed
//!   data sets. This is what makes the lab builder usable by `g1_parity.rs` as
//!   an oracle. The lab format is not persisted, so there is no golden file;
//!   the engine's golden files (`crates/gluon-storage/tests/golden/gb2/`) are
//!   out of scope.
//! - Direct checks of single rules, so a failure names the rule:
//!   - `rend` is the prefix sum of the `RunValue` lengths, `run_pages =
//!     ceil(rend[n-1] / 4096)`, and the run holds the values in entry order;
//!   - `rhash[j]` is XXH3-64 of run page *j* with `SEED_FILE`, and the last
//!     run page is zero past the run's end;
//!   - flags and kinds: `HAS_RUN` exactly when a kind is 4, `run_pages ≥ 1`
//!     and `rend_off`, `rhash_off` are non-zero; `HAS_LARGE`, `HAS_TOMBSTONE`,
//!     `ALL_PLAIN`, `CONT_PREV`, `CONT_NEXT`; bit 6 zero; `vend` steps;
//!     `prefix16`; the section offsets and the zeros between sections;
//!   - the trailer and the object seed;
//!   - the large extent: directory pages, padded segments, the reference.
//! - A group is position-independent: run pages and segments do not depend on
//!   the object; only trailers do.

mod groups_util;

use groups_util::*;

/// Data sets for the layout checks: `(context, model, C, O)`.
fn datasets() -> Vec<(String, Model, usize, usize)> {
    let mut out = Vec::new();
    for seed in seeds() {
        for (c, o) in cutoff_grid() {
            for shape in SHAPES {
                let m = random_model(seed * 4099 + c as u64 * 3 + o as u64, shape, 30, c, o, true);
                out.push((format!("seed {seed} C={c} O={o} shape {shape:?}"), m, c, o));
            }
        }
    }
    // Fixed: mixed classes around C = 1,024, values straddling run pages,
    // tombstones, and a key whose versions span key pages.
    let mut rng = SimRng::new(0x1A70);
    let mut m = Model::default();
    let lens = [
        0usize, 1, 1023, 1024, 1025, 2048, 2049, 4095, 4096, 4097, 9000, 65_536, 65_537,
    ];
    for (i, &len) in lens.iter().enumerate() {
        let key = format!("mixed/{i:03}").into_bytes();
        m.put(
            &key,
            1000 + i as u64,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
        if i % 2 == 0 {
            m.put(
                &key,
                500 + i as u64,
                Kind::Value,
                &value_bytes(&mut rng, 10 + i),
            );
        }
        if i % 4 == 1 {
            m.put(&key, 1500 + i as u64, Kind::Tombstone, &[]);
        }
    }
    for v in 0..150u64 {
        m.put(
            b"mixed/zz-hot",
            10_000 - v,
            Kind::Value,
            &value_bytes(&mut rng, 30 + (v as usize % 3) * 700),
        );
    }
    for (c, o) in [(1024usize, 0usize), (1024, 1024), (0, 0), (2048, 64)] {
        out.push((format!("fixed mixed C={c} O={o}"), m.clone(), c, o));
    }
    out
}

#[test]
fn byte_exact_against_oracle() {
    for (ctx, m, c, o) in datasets() {
        let t = build(&m, c, o, &ctx);
        let want = oracle_table(&m, c, o, OBJECT_ID, NONCE);
        assert_eq!(
            (t.meta.key_pages, t.meta.group_pages, t.meta.large_pages),
            (want.key_pages, want.group_pages, want.large_pages),
            "{ctx}: (key_pages, group_pages, large_pages)"
        );
        assert_eq!(t.pages.len(), want.pages.len(), "{ctx}: page count");
        let mut kind_of = vec!["run page"; want.pages.len()];
        for &p in &want.key_page_at {
            kind_of[p as usize] = "key page";
        }
        for k in kind_of.iter_mut().skip(want.group_pages as usize) {
            *k = "large region page";
        }
        for (p, (got, exp)) in t.pages.iter().zip(&want.pages).enumerate() {
            let d = if kind_of[p] == "key page" {
                diff_key_page(got.bytes(), exp)
            } else {
                diff_raw(got.bytes(), exp)
            };
            if let Some(d) = d {
                panic!("{ctx}: logical page {p} ({}): {d}", kind_of[p]);
            }
        }
        assert_eq!(
            t.fence, want.fence,
            "{ctx}: fence (page, run, front, last key, last seq)"
        );
    }
}

/// Every key page with its model entries.
fn pages_with_entries<'a>(
    t: &'a GroupTable,
    m: &Model,
    ctx: &str,
) -> Vec<(u32, &'a [u8; PAGE_SIZE], Vec<ModelEntry>)> {
    let entries = m.entries();
    let mut out = Vec::new();
    let mut at = 0usize;
    for p in key_page_numbers(t) {
        let b = t.pages[p as usize].bytes();
        let n = hdr(b).n;
        assert!(
            (1..=256).contains(&n) && at + n <= entries.len(),
            "{ctx}: key page at {p}: n = {n} with {} entries left",
            entries.len() - at
        );
        out.push((p, b, entries[at..at + n].to_vec()));
        at += n;
    }
    assert_eq!(
        at,
        entries.len(),
        "{ctx}: key pages hold {at} of {} entries",
        entries.len()
    );
    out
}

#[test]
fn rend_is_the_prefix_sum_of_run_values() {
    for (ctx, m, c, o) in datasets() {
        let t = build(&m, c, o, &ctx);
        for (p, b, es) in pages_with_entries(&t, &m, &ctx) {
            let h = hdr(b);
            let ctx = format!("{ctx} key page at {p}");
            let mut sum = 0u32;
            let mut run = Vec::new();
            let has_run = es
                .iter()
                .any(|e| class(c, o, e.kind, e.value.len(), e.same_key) == ValueKind::Run);
            if !has_run {
                assert_eq!(h.rend_off, 0, "{ctx}: rend_off without runs");
                assert_eq!(h.run_pages, 0, "{ctx}: run_pages without runs");
                continue;
            }
            for (i, e) in es.iter().enumerate() {
                if class(c, o, e.kind, e.value.len(), e.same_key) == ValueKind::Run {
                    sum += e.value.len() as u32;
                    run.extend_from_slice(&e.value);
                }
                assert_eq!(rend(b, &h, i), sum, "{ctx}: rend[{i}]");
            }
            assert!(sum as usize <= MAX_RUN_BYTES, "{ctx}: run of {sum} bytes");
            assert_eq!(
                h.run_pages,
                (sum as usize).div_ceil(PAGE_SIZE),
                "{ctx}: run_pages"
            );
            // The run is the values, back to back, in entry order.
            let got: Vec<u8> = (0..h.run_pages)
                .flat_map(|j| t.pages[p as usize + 1 + j].bytes().iter().copied())
                .collect();
            assert!(
                got[..run.len()] == run[..],
                "{ctx}: run bytes differ from the values in order"
            );
        }
    }
}

#[test]
fn rhash_is_xxh3_seed_file_of_each_run_page() {
    for (ctx, m, c, o) in datasets() {
        let t = build(&m, c, o, &ctx);
        for p in key_page_numbers(&t) {
            let b = t.pages[p as usize].bytes();
            let h = hdr(b);
            let ctx = format!("{ctx} key page at {p}");
            for j in 0..h.run_pages {
                let page = t.pages[p as usize + 1 + j].bytes();
                assert_eq!(
                    rhash(b, &h, j),
                    xxh3(page, SEED_FILE),
                    "{ctx}: rhash[{j}] is not XXH3-64(run page {j}, SEED_FILE)"
                );
            }
            if h.run_pages > 0 {
                let len = rend(b, &h, h.n - 1) as usize;
                let rem = len % PAGE_SIZE;
                if rem != 0 {
                    let last = t.pages[p as usize + h.run_pages].bytes();
                    assert!(
                        last[rem..].iter().all(|&x| x == 0),
                        "{ctx}: last run page not zero from {rem}"
                    );
                }
            }
        }
    }
}

fn assert_zero(b: &[u8], from: usize, to: usize, what: &str, ctx: &str) {
    assert!(from <= to, "{ctx}: {what}: range {from:#x}..{to:#x}");
    if let Some(i) = b[from..to].iter().position(|&x| x != 0) {
        panic!(
            "{ctx}: {what} ({from:#x}..{to:#x}) has a non-zero byte at {:#x}",
            from + i
        );
    }
}

#[test]
fn flags_kinds_offsets_and_prefix16() {
    for (ctx, m, c, o) in datasets() {
        let t = build(&m, c, o, &ctx);
        let pages = pages_with_entries(&t, &m, &ctx);
        let count = pages.len();
        for (k, (p, b, es)) in pages.iter().enumerate() {
            let h = hdr(*b);
            let ctx = format!("{ctx} key page {k} at {p}");
            let n = es.len();
            let classes: Vec<ValueKind> = es
                .iter()
                .map(|e| class(c, o, e.kind, e.value.len(), e.same_key))
                .collect();
            let cp = common_prefix(&es[0].key, &es[n - 1].key);

            assert_eq!(b[0x00], 0x02, "{ctx}: layout");
            assert_eq!(b[0x01], 0, "{ctx}: kind (key page)");
            assert_eq!(h.flags & !0x7F, 0, "{ctx}: flag bits above 6");
            assert_eq!(h.cp, cp, "{ctx}: cp_len");
            assert_eq!(b[0x09], 0, "{ctx}: ilevel");
            assert_eq!(le32(*b, 0x28), 0, "{ctx}: aux");

            // Flags against the entries.
            let has_run = classes.contains(&ValueKind::Run);
            let flag = |f: u16| h.flags & f != 0;
            assert_eq!(flag(HAS_RUN), has_run, "{ctx}: HAS_RUN");
            assert_eq!(
                h.run_pages >= 1,
                has_run,
                "{ctx}: run_pages >= 1 exactly when HAS_RUN"
            );
            assert_eq!(
                h.rend_off != 0,
                has_run,
                "{ctx}: rend_off != 0 exactly when HAS_RUN"
            );
            assert_eq!(
                h.rhash_off != 0,
                has_run,
                "{ctx}: rhash_off != 0 exactly when HAS_RUN"
            );
            assert!(
                h.run_pages <= MAX_RUN_PAGES,
                "{ctx}: run_pages {}",
                h.run_pages
            );
            assert_eq!(
                flag(HAS_LARGE),
                classes.contains(&ValueKind::Large),
                "{ctx}: HAS_LARGE"
            );
            assert_eq!(
                flag(HAS_TOMBSTONE),
                classes.contains(&ValueKind::Tombstone),
                "{ctx}: HAS_TOMBSTONE"
            );
            let plain = es
                .iter()
                .zip(&classes)
                .all(|(e, k)| *k == ValueKind::Inline && e.key.len() - cp >= 4);
            assert_eq!(flag(ALL_PLAIN), plain, "{ctx}: ALL_PLAIN");
            assert_eq!(flag(CONT_PREV), es[0].same_key, "{ctx}: CONT_PREV");
            let cont_next = k + 1 < count && pages[k + 1].2[0].same_key;
            assert_eq!(flag(CONT_NEXT), cont_next, "{ctx}: CONT_NEXT");
            if k == 0 {
                assert!(!flag(CONT_PREV), "{ctx}: key page 0 has CONT_PREV");
            }
            assert_eq!(
                flag(UNIQUE_KEYS),
                es[1..].iter().all(|e| !e.same_key),
                "{ctx}: UNIQUE_KEYS"
            );

            // Kinds bytes and value-end steps.
            let mut vprev = 0usize;
            for (i, (e, kc)) in es.iter().zip(&classes).enumerate() {
                let kb = b[kinds_at(i)];
                let valid = (e.key.len() - cp).min(4);
                assert_eq!(kb & 0x07, *kc as u8, "{ctx}: entry {i}: kind code");
                assert_eq!(
                    (kb >> 3) & 0x07,
                    (4 - valid) as u8,
                    "{ctx}: entry {i}: 4 - valid head bytes"
                );
                assert_eq!(kb & 0x40, 0, "{ctx}: entry {i}: kinds bit 6");
                assert_eq!(kb & SAME_KEY != 0, e.same_key, "{ctx}: entry {i}: SAME_KEY");
                let v = vend(*b, &h, i);
                let step = v
                    .checked_sub(vprev)
                    .unwrap_or_else(|| panic!("{ctx}: vend[{i}] decreases"));
                let want = match kc {
                    ValueKind::Inline => e.value.len(),
                    ValueKind::Large => 16,
                    ValueKind::Tombstone | ValueKind::Run => 0,
                };
                assert_eq!(step, want, "{ctx}: entry {i} ({kc:?}): vend step");
                vprev = v;
            }

            // prefix16.
            let p16 = cp.min(16);
            assert_eq!(&b[0x30..0x30 + p16], &es[0].key[..p16], "{ctx}: prefix16");
            assert_zero(*b, 0x30 + p16, 0x40, "prefix16 past cp_len", &ctx);
            assert_eq!(
                &b[h.kheap_off..h.kheap_off + cp],
                &es[0].key[..cp],
                "{ctx}: key heap prefix"
            );

            // Section offsets, in order, each at the next multiple of 8,
            // zeros between and after.
            let groups_end = 0x80 + 128 * n.div_ceil(16);
            let seq_end = if h.seq_w == 0 {
                assert_eq!(h.seq_off, 0, "{ctx}: seq_off with seq_w = 0");
                groups_end
            } else {
                assert_eq!(h.seq_off, groups_end, "{ctx}: seq_off");
                groups_end + n * h.seq_w
            };
            assert_eq!(h.vend_off, align8(seq_end), "{ctx}: vend_off");
            assert_zero(*b, seq_end, h.vend_off, "gap before vend", &ctx);
            let mut end = h.vend_off + 2 * n;
            if has_run {
                assert_eq!(h.rend_off, align8(end), "{ctx}: rend_off");
                assert_zero(*b, end, h.rend_off, "gap before rend", &ctx);
                end = h.rend_off + 4 * n;
            }
            assert_eq!(h.kheap_off, align8(end), "{ctx}: kheap_off");
            assert_zero(*b, end, h.kheap_off, "gap before key heap", &ctx);
            end = h.kheap_off + h.kheap_len;
            assert_eq!(h.vheap_off, align8(end), "{ctx}: vheap_off");
            assert_zero(*b, end, h.vheap_off, "gap before value heap", &ctx);
            end = h.vheap_off + h.vheap_len;
            if has_run {
                assert_eq!(h.rhash_off, align8(end), "{ctx}: rhash_off");
                assert_zero(*b, end, h.rhash_off, "gap before rhash", &ctx);
                end = h.rhash_off + 8 * h.run_pages;
            }
            assert!(end <= PAYLOAD_END, "{ctx}: sections end at {end:#x}");
            assert_zero(*b, end, PAYLOAD_END, "payload after the last section", &ctx);

            // Fence entry.
            let f = &t.fence[k];
            assert_eq!(f.page, *p, "{ctx}: fence page");
            assert_eq!(f.run as usize, h.run_pages, "{ctx}: fence run");
            assert_eq!(
                f.front as usize,
                h.vheap_off.div_ceil(64),
                "{ctx}: fence front"
            );
            assert!((1..=64).contains(&f.front), "{ctx}: front {}", f.front);
            assert_eq!(f.last_key, es[n - 1].key, "{ctx}: fence last key");
            assert_eq!(f.last_seq, es[n - 1].seq, "{ctx}: fence last seq");
        }
        // The last key page has CONT_NEXT clear; key pages tile the region.
        let last = hdr(pages[count - 1].1);
        assert_eq!(
            last.flags & CONT_NEXT,
            0,
            "{ctx}: last key page has CONT_NEXT"
        );
        assert_eq!(
            pages[count - 1].0 as usize + 1 + last.run_pages,
            t.meta.group_pages as usize,
            "{ctx}: the last group ends at group_pages"
        );
        assert_eq!(count, t.meta.key_pages as usize, "{ctx}: key_pages");
    }
}

#[test]
fn trailers_and_object_seed() {
    for (oid, nonce) in [(0u64, 0u64), (OBJECT_ID, NONCE), (u64::MAX, 1)] {
        assert_eq!(
            gluon_lab::groups::object_seed(oid, nonce),
            seed_of(oid, nonce),
            "object_seed({oid:#x}, {nonce:#x})"
        );
    }
    for (ctx, m, c, o) in datasets().into_iter().take(6) {
        let t = build(&m, c, o, &ctx);
        let seed = seed_of(OBJECT_ID, NONCE);
        for p in key_page_numbers(&t) {
            let b = t.pages[p as usize].bytes();
            let ctx = format!("{ctx} key page at {p}");
            assert_eq!(le64(b, 0xFE8), OBJECT_ID, "{ctx}: trailer object_id");
            assert_eq!(le32(b, 0xFF0), p, "{ctx}: trailer page_no");
            assert_eq!(b[0xFF4], 1, "{ctx}: trailer page_type");
            assert_eq!(b[0xFF5], 0, "{ctx}: trailer codec");
            assert_eq!(le16(b, 0xFF6), 0, "{ctx}: trailer reserved");
            assert_eq!(
                le64(b, 0xFF8),
                xxh3(&b[..0xFF8], seed),
                "{ctx}: trailer checksum"
            );
        }
    }
}

#[test]
fn large_extent_layout() {
    // 65,537 B: 2 segments, 1 directory page, 16 + 1 segment pages.
    // 200,000 B: 4 segments (3 full), 1 directory page, 49 segment pages.
    let mut rng = SimRng::new(0x1A26E);
    let a = value_bytes(&mut rng, 65_537);
    let bv = value_bytes(&mut rng, 200_000);
    let mut m = Model::default();
    m.put(b"a", 9, Kind::Value, &a);
    m.put(b"b", 8, Kind::Value, b"inline");
    m.put(b"c", 7, Kind::Value, &bv);
    let ctx = "fixed large extents";
    let t = build(&m, 1024, 0, ctx);
    assert_eq!(t.meta.group_pages, 1, "{ctx}: group_pages");
    assert_eq!(
        t.meta.large_pages,
        (1 + 17) + (1 + 49),
        "{ctx}: large_pages"
    );
    let b = t.pages[0].bytes();
    let h = hdr(b);
    assert_eq!(h.flags & HAS_LARGE, HAS_LARGE, "{ctx}: HAS_LARGE");
    let seed = seed_of(OBJECT_ID, NONCE);
    let mut first = 0u32;
    for (i, v) in [(0usize, &a), (2, &bv)] {
        let start = if i == 0 { 0 } else { vend(b, &h, i - 1) };
        assert_eq!(vend(b, &h, i) - start, 16, "{ctx}: entry {i}: slot size");
        let r = &b[h.vheap_off + start..h.vheap_off + start + 16];
        assert_eq!(le32(r, 0), first, "{ctx}: entry {i}: first_page");
        assert_eq!(le32(r, 4) as usize, v.len(), "{ctx}: entry {i}: len");
        let segs: Vec<&[u8]> = v.chunks(SEGMENT).collect();
        let dir_no = t.meta.group_pages + first;
        let dir = t.pages[dir_no as usize].bytes();
        assert_eq!(
            le64(dir, 0xFE8),
            OBJECT_ID,
            "{ctx}: entry {i}: directory object_id"
        );
        assert_eq!(
            le32(dir, 0xFF0),
            dir_no,
            "{ctx}: entry {i}: directory page_no"
        );
        assert_eq!(dir[0xFF4], 5, "{ctx}: entry {i}: directory page_type");
        assert_eq!(dir[0xFF5], 0, "{ctx}: entry {i}: directory codec");
        assert_eq!(
            le64(dir, 0xFF8),
            xxh3(&dir[..0xFF8], seed),
            "{ctx}: entry {i}: directory checksum"
        );
        let mut page = dir_no as usize + 1;
        let mut entries = Vec::new();
        for (j, s) in segs.iter().enumerate() {
            let np = s.len().div_ceil(PAGE_SIZE);
            let mut padded = vec![0u8; np * PAGE_SIZE];
            padded[..s.len()].copy_from_slice(s);
            let got: Vec<u8> = (page..page + np)
                .flat_map(|q| t.pages[q].bytes().iter().copied())
                .collect();
            assert!(
                got == padded,
                "{ctx}: entry {i}: segment {j} bytes or padding"
            );
            let e = xxh3(&padded, SEED_FILE);
            assert_eq!(le64(dir, 8 * j), e, "{ctx}: entry {i}: directory entry {j}");
            entries.extend_from_slice(&e.to_le_bytes());
            page += np;
        }
        assert_zero(
            dir,
            8 * segs.len(),
            0xFE8,
            "directory payload past its entries",
            ctx,
        );
        assert_eq!(
            le64(r, 8),
            xxh3(&entries, SEED_FILE),
            "{ctx}: entry {i}: check"
        );
        first = (page - t.meta.group_pages as usize) as u32;
    }
    assert_eq!(
        first, t.meta.large_pages,
        "{ctx}: extents tile the large region"
    );
}

#[test]
fn groups_are_position_independent() {
    for (ctx, m, c, o) in datasets().into_iter().take(8) {
        let t1 = build_with(&m, c, o, 1, 2, &ctx);
        let t2 = build_with(&m, c, o, 0xABCD_EF01, 0x1234, &ctx);
        assert_eq!(t1.pages.len(), t2.pages.len(), "{ctx}: page count");
        let kps = key_page_numbers(&t1);
        let mut is_key = vec![false; t1.pages.len()];
        for &p in &kps {
            is_key[p as usize] = true;
        }
        for (p, (a, b)) in t1.pages.iter().zip(&t2.pages).enumerate() {
            let (a, b) = (a.bytes(), b.bytes());
            if is_key[p] {
                assert!(
                    a[..0xFE8] == b[..0xFE8],
                    "{ctx}: key page {p}: payload depends on the object ({:?})",
                    diff_key_page(&a[..0xFE8], &b[..0xFE8])
                );
            } else if p < t1.meta.group_pages as usize {
                assert!(a == b, "{ctx}: run page {p} depends on the object");
            }
        }
        // Same object, same bytes.
        let t3 = build_with(&m, c, o, 1, 2, &ctx);
        for (p, (a, b)) in t1.pages.iter().zip(&t3.pages).enumerate() {
            assert!(
                a.bytes() == b.bytes(),
                "{ctx}: page {p} differs between two builds"
            );
        }
    }
}
