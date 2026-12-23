//! Hostile tables, every checksum recomputed, each an error and never a panic.
//!
//! - **Footer** ([`parse_footer`], one rule broken per case): magic,
//!   version, flags, identity, tiling, window fields, filter fields, index
//!   fields, reserved bytes, `C`/`O` bounds, `group_pages` against
//!   `key_pages`, the run and large byte counters, keys and seqs, trailer.
//! - **Whole tables** (open, then every entry, `get` and descent, at every
//!   level): a table one page short or long, a wrong nonce; index pages
//!   (self-naming `aux`, overlapping `run`, a wrong `front`, `run` 65,
//!   `front` 0 and 65, 1- and 3-byte level 0 values, a last child short of
//!   `group_pages`, a non-empty value above level 0, a tombstone kind, the
//!   wrong kind or page type); group position (two key pages swapped and
//!   restamped, `CONT_NEXT` on the last key page, `CONT_PREV` on the
//!   first); the large directory; `GF2` (`first_block`, `planes`, `plane`,
//!   `n_blocks`, `slots`, unused slots, layout, hash, reserved bytes, a
//!   footer whose planes disagree with the pages); a flipped byte in every
//!   page, a truncated file.
//! - **One broken rule per case**: key pages swapped within a level 0 page;
//!   groups and their separators swapped across a level 0 page boundary; a
//!   middle `CONT_NEXT` cleared; an upper separator lowered; a footer `largest`
//!   that disagrees with level
//!   0.
//! - Every whole-table case is read against its model, point reads first
//!   and on their own: each answer `Corruption` or the model's, then the scan.
//! - The named tests of two canaries (`named::*`).

mod fmta_util;
mod g1_util;
mod g2_util;
mod g3a_util;

use g3a_util::*;

// ───────────────────────────── bases ─────────────────────────────

/// Runs, large values, tombstones, old versions, several key pages and two
/// filter pages (100 bits per key), at `C` = 0.
fn base_mixed() -> (Model, RefTable) {
    let m = random_model(0x0038_0003, Shape::TenantEntityId, 400, 0, 0, true);
    let o = Table2Options {
        groups: cfg_co(0, 0),
        filter_millibits_per_key: 100_000,
    };
    let t = ref_table(&m, &o, ID, 1);
    assert!(t.footer.large_pages > 0, "test bug: no large region");
    assert!(
        t.footer.group_pages > t.footer.key_pages,
        "test bug: no runs"
    );
    assert!(t.footer.key_pages >= 4, "test bug: few key pages");
    assert_eq!(t.footer.filter_pages_per_plane, 2, "test bug: filter pages");
    (m, t)
}

/// Inline values only (`C` = 2,048, values under 100 bytes): `group_pages
/// = key_pages`, no large region.
fn base_inline() -> (Model, RefTable) {
    let mut rng = SimRng::new(0x0038_0004);
    let mut m = Model::default();
    for k in 0..1500u32 {
        let len = rng.below(100) as usize;
        m.put(
            format!("inl/{k:06}").as_bytes(),
            10 + u64::from(k),
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    let t = ref_table(&m, &topts_co(2048, 0), ID, 1);
    assert_eq!(t.footer.group_pages, t.footer.key_pages, "test bug: runs");
    assert_eq!(t.footer.large_pages, 0, "test bug: large");
    assert!(t.footer.key_pages >= 4, "test bug: few key pages");
    (m, t)
}

// ───────────────────────────── footer ─────────────────────────────

/// Recomputes the tiling of `f` from `group_pages`, `large_pages`, the
/// filter and the index; returns the object's page count.
fn retile(f: &mut Footer) -> u32 {
    f.large_first = f.group_pages;
    f.filter_first = f.group_pages + f.large_pages;
    f.index_first = f.filter_first + u32::from(f.filter_planes) * f.filter_pages_per_plane;
    f.index_root = (f.index_first + f.index_pages).wrapping_sub(1);
    f.index_first + f.index_pages + 1
}

type Edit = fn(&mut Footer, &mut u32);
type Raw = fn(&mut PageBuf, &Footer);

fn no_edit(_: &mut Footer, _: &mut u32) {}
fn no_raw(_: &mut PageBuf, _: &Footer) {}

/// Encodes the base footer with `edit` (struct fields, page count) and
/// `raw` (bytes, before the seal), seals it at the last page, and requires
/// `parse_footer` to say `Corruption`, or for a newer build's footer
/// `UnsupportedVersion`.
fn footer_rejects(base: &RefTable, name: &str, edit: Edit, raw: Raw) {
    let mut f = base.footer.clone();
    let mut pages = base.n_pages();
    edit(&mut f, &mut pages);
    let mut b = encode_footer_raw(&f);
    raw(&mut b, &f);
    seal_page(&mut b, &ID, pages.wrapping_sub(1), PAGE_TYPE_FOOTER);
    let r = no_panic(|| parse_footer(&b, pages, &ID))
        .unwrap_or_else(|p| panic!("footer {name}: parse_footer panicked: {p}"));
    let newer = fmta_util::newer_footer(&b, pages, ID.object_id, seed_of(&ID));
    match r {
        Ok(f) => panic!("footer {name}: accepted: {f:?}"),
        Err(e) => fmta_util::check_refusal(&e, newer, &format!("footer {name}")),
    }
}

#[test]
fn the_reference_footers_parse() {
    for (name, t) in [("mixed", base_mixed().1), ("inline", base_inline().1)] {
        let fp = t.footer_page();
        let got = parse_footer(&t.pages[fp as usize], t.n_pages(), &ID)
            .unwrap_or_else(|e| panic!("{name}: the reference footer: {e}"));
        assert_eq!(got, t.footer, "{name}: decoded footer");
    }
}

#[test]
fn hostile_footers() {
    let (_, base) = base_mixed();
    let cases: Vec<(&str, Edit, Raw)> = vec![
        ("magic", no_edit, |b, _| b[0] ^= 1),
        ("version 2", no_edit, |b, _| put32(b, 0x08, 2)),
        ("version 4", no_edit, |b, _| put32(b, 0x08, 4)),
        ("flags", no_edit, |b, _| put32(b, 0x0C, 1)),
        ("object_id", |f, _| f.object_id ^= 1, no_raw),
        ("nonce", |f, _| f.nonce ^= 1, no_raw),
        ("store_uuid", |f, _| f.store_uuid[5] ^= 1, no_raw),
        ("origin_shard", |f, _| f.origin_shard ^= 1, no_raw),
        ("key_pages 0", |f, _| f.key_pages = 0, no_raw),
        (
            "group_pages < key_pages",
            |f, p| {
                f.group_pages = f.key_pages - 1;
                *p = retile(f);
            },
            no_raw,
        ),
        (
            "group_pages = 66 x key_pages",
            |f, p| {
                f.key_pages = 1;
                f.group_pages = 66;
                f.run_value_bytes = f.run_value_bytes.min(65 * 4096);
                *p = retile(f);
            },
            no_raw,
        ),
        (
            "large_first != group_pages",
            |f, _| {
                f.large_first += 1;
                f.large_pages -= 1;
            },
            no_raw,
        ),
        ("window_first", no_edit, |b, f| {
            put32(b, 0x44, f.group_pages + f.large_pages)
        }),
        ("window_pages", no_edit, |b, _| put32(b, 0x48, 1)),
        ("window_keys", no_edit, |b, _| put32(b, 0x4C, 1)),
        ("filter_first + 1", |f, _| f.filter_first += 1, no_raw),
        (
            "filter_planes 3",
            |f, p| {
                f.filter_planes = 3;
                f.filter_pages_per_plane = f.filter_blocks.div_ceil(126 * 3);
                *p = retile(f);
            },
            no_raw,
        ),
        (
            "filter_planes 8",
            |f, p| {
                f.filter_planes = 8;
                f.filter_pages_per_plane = f.filter_blocks.div_ceil(126 * 8);
                *p = retile(f);
            },
            no_raw,
        ),
        (
            "filter_planes 0 with filter fields",
            |f, p| {
                f.filter_planes = 0;
                *p = retile(f);
            },
            no_raw,
        ),
        (
            "filter_pages_per_plane + 1",
            |f, p| {
                f.filter_pages_per_plane += 1;
                *p = retile(f);
            },
            no_raw,
        ),
        (
            "filter_blocks 0",
            |f, p| {
                f.filter_blocks = 0;
                f.filter_pages_per_plane = 0;
                *p = retile(f);
            },
            no_raw,
        ),
        ("filter_hash 2", no_edit, |b, _| b[0x61] = 2),
        ("index_levels 0", |f, _| f.index_levels = 0, no_raw),
        ("index_root + 1", |f, _| f.index_root += 1, no_raw),
        ("index_pages + 1", |f, _| f.index_pages += 1, no_raw),
        ("one page more than the tiling", |_, p| *p += 1, no_raw),
        ("byte 0x63", no_edit, |b, _| b[0x63] = 1),
        ("byte 0xAE", no_edit, |b, _| b[0xAE] = 1),
        ("byte 0xC4", no_edit, |b, _| b[0xC4] = 1),
        ("byte 0xFF", no_edit, |b, _| b[0xFF] = 1),
        ("byte past smallest", no_edit, |b, f| {
            b[0x100 + f.smallest.len()] = 1
        }),
        ("byte past largest", no_edit, |b, f| {
            b[0x500 + f.largest.len()] = 1
        }),
        ("byte 0x900", no_edit, |b, _| b[0x900] = 1),
        ("byte 0xFE7", no_edit, |b, _| b[0xFE7] = 1),
        ("inline_max 2049", |f, _| f.inline_max = 2049, no_raw),
        (
            "old_inline_max > inline_max",
            |f, _| f.old_inline_max = f.inline_max + 1,
            no_raw,
        ),
        (
            "run_value_bytes above the run pages",
            |f, _| {
                f.run_value_bytes = u64::from(f.group_pages - f.key_pages) * 4096 + 1;
                f.raw_value_bytes = f
                    .raw_value_bytes
                    .max(f.run_value_bytes + f.large_value_bytes);
            },
            no_raw,
        ),
        (
            "run_value_bytes 0 with run pages",
            |f, _| f.run_value_bytes = 0,
            no_raw,
        ),
        (
            "large_value_bytes above the large pages",
            |f, _| {
                f.large_value_bytes = u64::from(f.large_pages) * 4096 + 1;
                f.raw_value_bytes = f
                    .raw_value_bytes
                    .max(f.run_value_bytes + f.large_value_bytes);
            },
            no_raw,
        ),
        (
            "large_value_bytes 0 with large pages",
            |f, _| f.large_value_bytes = 0,
            no_raw,
        ),
        (
            "run + large above raw_value_bytes",
            |f, _| f.raw_value_bytes = f.run_value_bytes + f.large_value_bytes - 1,
            no_raw,
        ),
        ("smallest_len 1025", no_edit, |b, _| put16(b, 0xA8, 1025)),
        ("largest_len 1025", no_edit, |b, _| put16(b, 0xAA, 1025)),
        (
            "smallest above largest",
            |f, _| std::mem::swap(&mut f.smallest, &mut f.largest),
            no_raw,
        ),
        (
            "tcp_len above smallest_len",
            |f, _| f.tcp_len = f.smallest.len() as u16 + 1,
            no_raw,
        ),
        (
            "min_seq above max_seq",
            |f, _| f.min_seq = f.max_seq + 1,
            no_raw,
        ),
        (
            "max_seq above MAX_SEQ",
            |f, _| f.max_seq = MAX_SEQ + 1,
            no_raw,
        ),
    ];
    for (name, edit, raw) in cases {
        footer_rejects(&base, name, edit, raw);
    }

    let (_, inl) = base_inline();
    footer_rejects(
        &inl,
        "run_value_bytes with no run pages",
        |f, _| {
            f.run_value_bytes = 1;
            f.raw_value_bytes += 1;
        },
        no_raw,
    );
    footer_rejects(
        &inl,
        "large_value_bytes with no large pages",
        |f, _| {
            f.large_value_bytes = 1;
            f.raw_value_bytes += 1;
        },
        no_raw,
    );
}

/// `raw_key_bytes ≤ entries × 1,024` (`MAX_KEY_LEN`, written out to pin
/// the limit): the table cache sizes a table's metadata by the mean key
/// length.
#[test]
fn footer_raw_key_bytes_bound() {
    for (name, base) in [("mixed", base_mixed().1), ("inline", base_inline().1)] {
        let pages = base.n_pages();
        let max = base.footer.entries * 1024;
        let parse = |raw_key_bytes: u64| {
            let f = Footer {
                raw_key_bytes,
                ..base.footer.clone()
            };
            let mut b = encode_footer_raw(&f);
            seal_page(&mut b, &ID, pages - 1, PAGE_TYPE_FOOTER);
            let r = no_panic(|| parse_footer(&b, pages, &ID))
                .unwrap_or_else(|p| panic!("{name}: raw_key_bytes {raw_key_bytes}: panicked: {p}"));
            (f, r)
        };
        let (f, r) = parse(max);
        let got = r.unwrap_or_else(|e| panic!("{name}: raw_key_bytes at the bound: {e}"));
        assert_eq!(got, f, "{name}: decoded footer");
        for over in [max + 1, u64::MAX] {
            let (_, r) = parse(over);
            assert!(
                is_corruption(&r),
                "{name}: raw_key_bytes {over} (bound {max}): not Corruption: {r:?}"
            );
        }
    }
}

#[test]
fn hostile_footer_trailers() {
    let (_, base) = base_mixed();
    let n = base.n_pages();
    let fp = base.footer_page() as usize;
    let good = base.pages[fp];
    let mut cases: Vec<(&str, PageBuf)> = Vec::new();
    let mut b = good;
    b[0xFF8] ^= 1;
    cases.push(("checksum", b));
    let mut b = good;
    b[0x30] ^= 1;
    cases.push(("payload byte, old checksum", b));
    let mut b = good;
    b[0xFF4] = 1;
    reseal(&mut b, seed_of(&ID));
    cases.push(("page_type 1", b));
    let mut b = good;
    put16(&mut b, 0xFF6, 1);
    reseal(&mut b, seed_of(&ID));
    cases.push(("trailer reserved", b));
    let mut b = good;
    put32(&mut b, 0xFF0, n - 2);
    reseal(&mut b, seed_of(&ID));
    cases.push(("page_no", b));
    let mut b = good;
    put64(&mut b, 0xFE8, ID.object_id ^ 1);
    reseal(&mut b, seed_of(&ID));
    cases.push(("trailer object_id", b));
    for (name, b) in cases {
        let r = no_panic(|| parse_footer(&b, n, &ID))
            .unwrap_or_else(|p| panic!("footer {name}: panicked: {p}"));
        assert!(is_corruption(&r), "footer {name}: not Corruption: {r:?}");
    }
    // Codec 1 is a retired pre-release codec: another build's file, not damage.
    let mut b = good;
    b[0xFF5] = 1;
    reseal(&mut b, seed_of(&ID));
    let r = no_panic(|| parse_footer(&b, n, &ID))
        .unwrap_or_else(|p| panic!("footer codec 1: panicked: {p}"));
    assert!(
        matches!(r, Err(Error::UnsupportedVersion { .. })),
        "footer codec 1: not UnsupportedVersion: {r:?}"
    );
    // Sealed under another object's seed (another nonce).
    let other = ObjectIdentity {
        nonce: ID.nonce ^ 0x55,
        ..ID
    };
    let r = parse_footer(&good, n, &other);
    assert!(is_corruption(&r), "footer under another nonce: {r:?}");
}

// ───────────────────────────── whole tables ─────────────────────────────

#[test]
fn the_reference_tables_read_back() {
    // The bases themselves are valid: what the hostile cases mutate.
    for (name, (m, t)) in [("mixed", base_mixed()), ("inline", base_inline())] {
        let tb = open_ok(&t.pages, ID, scalar(), name);
        check_table(&tb, &m, &t.config, name, &mut SimRng::new(1));
        read_everything(&t.pages, t.n_pages(), ID, scalar(), &m)
            .unwrap_or_else(|e| panic!("{name}: read_everything: {e}"));
    }
}

#[test]
fn hostile_object_length_and_identity() {
    let (m, t) = base_mixed();
    let n = t.n_pages();
    assert_hostile(
        &t.pages[..n as usize - 1],
        n,
        ID,
        &m,
        "a table one page short",
    );
    assert_hostile(&t.pages, n - 1, ID, &m, "a manifest one page short");
    assert_hostile(&t.pages, n + 1, ID, &m, "a manifest one page long");
    let mut bytes = t.pages.as_flattened().to_vec();
    bytes.pop();
    for k in levels() {
        let (fs, path) = fs_with_bytes(&bytes, &ID);
        let r = no_panic(|| read_everything_at(&fs, &path, n, ID, k, &m)).unwrap();
        assert!(is_corruption(&r), "a table one byte short: {r:?}");
    }
    for other in [
        ObjectIdentity {
            nonce: ID.nonce ^ 1,
            ..ID
        },
        ObjectIdentity {
            object_id: ID.object_id ^ 1,
            ..ID
        },
        ObjectIdentity {
            origin_shard: ID.origin_shard ^ 1,
            ..ID
        },
        ObjectIdentity {
            store_uuid: [0; 16],
            ..ID
        },
    ] {
        assert_hostile(&t.pages, n, other, &m, &format!("opened as {other:?}"));
    }
}

/// A key page ordinal of `t` whose level 0 `run` can grow by one.
fn growable(t: &RefTable) -> usize {
    (0..t.region.refs.len() - 1)
        .find(|&i| t.region.refs[i].run < 64)
        .expect("test bug: no group with a run below 64")
}

#[test]
fn hostile_index_level0() {
    let (m, base) = base_mixed();
    let i = growable(&base);
    let (pj, e) = level0_slot(&base, i);
    type L0 = fn(&mut Vec<u8>);
    let cases: Vec<(&str, L0)> = vec![
        (
            "run + 1 (children overlap; the tiling passes group_pages)",
            |v| v[0] += 1,
        ),
        ("run 65", |v| v[0] = 65),
        ("front + 1", |v| {
            v[1] = if v[1] < 64 { v[1] + 1 } else { v[1] - 1 }
        }),
        ("front 0", |v| v[1] = 0),
        ("front 65", |v| v[1] = 65),
        ("a 1-byte value", |v| v.truncate(1)),
        ("a 3-byte value", |v| v.push(0)),
        ("an empty value", |v| v.clear()),
    ];
    for (name, f) in cases {
        let mut t = ref_table_like(&base);
        f(&mut t.levels[0][pj].entries[e].value);
        t.reencode_index_and_footer();
        assert_hostile(
            &t.pages,
            t.n_pages(),
            ID,
            &m,
            &format!("index level 0: {name}"),
        );
    }

    // The last child ends short of group_pages: the last level 0 entry is
    // dropped, key_pages and the parent's separator follow it.
    let mut t = ref_table_like(&base);
    let last = t.levels[0].len() - 1;
    assert!(
        t.levels[0][last].entries.len() >= 2,
        "test bug: the last level 0 page has one entry"
    );
    t.levels[0][last].entries.pop();
    t.levels[0][last].cont_next = false;
    t.footer.key_pages -= 1;
    if t.levels.len() >= 2 {
        let nl = t.levels[0][last].entries.last().unwrap().clone();
        let up = t.levels[1].len() - 1;
        let pe = t.levels[1][up].entries.last_mut().unwrap();
        pe.key = nl.key;
        pe.seq = nl.seq;
    }
    t.reencode_index_and_footer();
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "index: the last child short of group_pages",
    );
}

/// A fresh copy of a reference table (the bases are rebuilt per case).
fn ref_table_like(t: &RefTable) -> RefTable {
    RefTable {
        id: t.id,
        config: t.config,
        pages: t.pages.clone(),
        region: OracleRegion {
            pages: Vec::new(),
            key_pages: t.region.key_pages,
            group_pages: t.region.group_pages,
            large_pages: t.region.large_pages,
            partition: t.region.partition.clone(),
            refs: t.region.refs.clone(),
            entries: t.region.entries.clone(),
            closed_by: t.region.closed_by.clone(),
        },
        filter: t.filter.clone(),
        levels: t.levels.clone(),
        footer: t.footer.clone(),
    }
}

#[test]
fn hostile_index_upper_levels() {
    let (base, j) = named::deep_index_table();
    let m = named::deep_model();

    // Self-naming aux at level 1 (whole table: open or descent).
    let mut t = ref_table_like(&base);
    t.levels[1][j].aux = t.levels[1][j].page_no;
    t.reencode_index_and_footer();
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "index: a level 1 page whose aux names itself",
    );

    // The root names a level 0 page as its first child (skips a level).
    let mut t = ref_table_like(&base);
    let root = t.levels.len() - 1;
    t.levels[root][0].aux = t.levels[0][0].page_no;
    t.reencode_index_and_footer();
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "index: the root's aux names level 0",
    );

    // A level whose pages all name the same children.
    let mut t = ref_table_like(&base);
    let a = t.levels[1][0].aux;
    for p in t.levels[1].iter_mut() {
        p.aux = a;
    }
    t.reencode_index_and_footer();
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "index: a level naming the same children",
    );

    // A non-empty value above level 0.
    let mut t = ref_table_like(&base);
    t.levels[1][0].entries[0].value = vec![0];
    t.reencode_index_and_footer();
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "index: a 1-byte value at level 1",
    );

    // A tombstone kind on an index page.
    let mut t = ref_table_like(&base);
    t.levels[1][0].entries[0].vk = ValueKind::Tombstone;
    t.reencode_index_and_footer();
    assert_hostile(&t.pages, t.n_pages(), ID, &m, "index: a tombstone entry");

    // A level 1 page's ilevel says 0.
    let mut t = ref_table_like(&base);
    t.levels[1][0].level = 0;
    t.reencode_index_and_footer();
    assert_hostile(&t.pages, t.n_pages(), ID, &m, "index: ilevel 0 at level 1");

    // Index index_levels in the footer one more and one less.
    for d in [1i32, -1] {
        let mut t = ref_table_like(&base);
        t.footer.index_levels = (i32::from(t.footer.index_levels) + d) as u8;
        t.reencode_index_and_footer();
        assert_hostile(
            &t.pages,
            t.n_pages(),
            ID,
            &m,
            &format!("index_levels {d:+}"),
        );
    }

    // Raw bytes of an index page, resealed: kind 0, page_type 1, aux of a
    // level 0 page off by one, HAS_RUN set.
    let p = base.levels[0][1].page_no;
    type R = fn(&mut PageBuf);
    let raws: Vec<(&str, R)> = vec![
        ("kind 0", |b| b[0x01] = 0),
        ("page_type 1", |b| b[0xFF4] = 1),
        ("aux + 1", |b| {
            let v = le32(b, 0x28) + 1;
            put32(b, 0x28, v)
        }),
        ("HAS_RUN", |b| {
            let v = le16(b, 0x02) | HAS_RUN;
            put16(b, 0x02, v)
        }),
    ];
    for (name, f) in raws {
        let mut t = ref_table_like(&base);
        f(&mut t.pages[p as usize]);
        t.reseal(p);
        assert_hostile(
            &t.pages,
            t.n_pages(),
            ID,
            &m,
            &format!("index page {p}: {name}"),
        );
    }
}

#[test]
fn hostile_group_position() {
    let (m, base) = base_inline();
    // Two adjacent key pages (no runs) swapped, each restamped for its new
    // position and resealed: each disagrees with the level 0 entry that
    // names its position.
    let mut t = ref_table_like(&base);
    t.pages.swap(1, 2);
    for p in [1u32, 2] {
        put32(&mut t.pages[p as usize], 0xFF0, p);
        t.reseal(p);
    }
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "two key pages swapped and restamped",
    );

    // CONT_NEXT on the last key page.
    let mut t = ref_table_like(&base);
    let k = t.region.partition.len() - 1;
    let part = t.region.partition[k].clone();
    let p = t.region.refs[k].page;
    let (page, _) = encode_key_page(&t.region.entries[part], true, p, ID.object_id, seed_of(&ID));
    t.pages[p as usize] = page;
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "CONT_NEXT on the last key page",
    );

    // CONT_PREV (and SAME_KEY on entry 0) on key page 0.
    let mut t = ref_table_like(&base);
    let part = t.region.partition[0].clone();
    let mut es = t.region.entries[part].to_vec();
    es[0].same_key = true;
    let next_same = t.region.entries[t.region.partition[1].start].same_key;
    let (page, _) = encode_key_page(&es, next_same, 0, ID.object_id, seed_of(&ID));
    t.pages[0] = page;
    assert_hostile(&t.pages, t.n_pages(), ID, &m, "CONT_PREV on key page 0");

    // A key page restamped as another object's (its own seed).
    let mut t = ref_table_like(&base);
    put64(&mut t.pages[1], 0xFE8, ID.object_id ^ 1);
    t.reseal(1);
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "a key page of another object_id",
    );
}

#[test]
fn hostile_large_directory() {
    let (m, base) = base_mixed();
    let e = base
        .region
        .entries
        .iter()
        .find(|e| e.vk == ValueKind::Large)
        .expect("test bug: no large value");
    let r = e.large_ref.expect("large ref");
    let first = le32(&r, 0);
    let segs = e.value.len().div_ceil(SEGMENT_SIZE);
    assert!(segs < DIR_ENTRIES, "test bug: a full directory page");
    let dir = base.footer.group_pages + first;

    let mut t = ref_table_like(&base);
    t.pages[dir as usize][8 * segs] = 1;
    t.reseal(dir);
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "a large directory with a non-zero unused entry",
    );

    let mut t = ref_table_like(&base);
    put32(&mut t.pages[dir as usize], 0xFF0, dir + 1);
    t.reseal(dir);
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "a large directory with the wrong page_no",
    );

    let mut t = ref_table_like(&base);
    t.pages[dir as usize][0xFF4] = 1;
    t.reseal(dir);
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "a large directory with page_type 1",
    );

    // The last segment's padding, with its directory entry and the
    // reference's check left as they were (the hash covers the padding).
    let mut t = ref_table_like(&base);
    let last_page = dir + 1 + (e.value.len().div_ceil(PAGE_SIZE) as u32) - 1;
    let tail = e.value.len() % PAGE_SIZE;
    if tail != 0 {
        t.pages[last_page as usize][tail] = 1;
        assert_hostile(
            &t.pages,
            t.n_pages(),
            ID,
            &m,
            "a large segment with non-zero padding",
        );
    }
}

#[test]
fn hostile_filter_pages() {
    let (m, base) = base_mixed();
    let f0 = base.footer.filter_first;
    let f1 = f0 + 1;
    let last_slots = base.filter.len() as u32 - 126;
    type R = fn(&mut PageBuf);
    let cases: Vec<(&str, u32, R)> = vec![
        ("first_block of page 1 is 0", f1, |b| put32(b, 0x08, 0)),
        ("first_block of page 1 is 127", f1, |b| put32(b, 0x08, 127)),
        ("first_block of page 0 is 1", f0, |b| put32(b, 0x08, 1)),
        ("planes 2", f0, |b| b[0x02] = 2),
        ("planes 4", f1, |b| b[0x02] = 4),
        ("planes 0", f0, |b| b[0x02] = 0),
        ("plane 1 of 1", f1, |b| b[0x03] = 1),
        ("n_blocks + 1", f0, |b| {
            let v = le32(b, 0x04) + 1;
            put32(b, 0x04, v)
        }),
        ("slots - 1 on the last page", f1, |b| {
            let v = le16(b, 0x0C) - 1;
            put16(b, 0x0C, v)
        }),
        ("slots 127", f0, |b| put16(b, 0x0C, 127)),
        ("layout 3", f0, |b| b[0x00] = 3),
        ("hash 2", f0, |b| b[0x01] = 2),
        ("reserved 0x0E", f0, |b| b[0x0E] = 1),
        ("reserved 0x1F", f1, |b| b[0x1F] = 1),
        ("byte 0xFE0", f0, |b| b[0xFE0] = 1),
        ("page_type 1", f0, |b| b[0xFF4] = 1),
    ];
    for (name, p, f) in cases {
        let mut t = ref_table_like(&base);
        f(&mut t.pages[p as usize]);
        t.reseal(p);
        assert_hostile(
            &t.pages,
            t.n_pages(),
            ID,
            &m,
            &format!("GF2 page {p}: {name}"),
        );
    }
    // An unused slot of the last page non-zero.
    let mut t = ref_table_like(&base);
    t.pages[f1 as usize][0x20 + 32 * last_slots as usize] = 1;
    t.reseal(f1);
    assert_hostile(&t.pages, t.n_pages(), ID, &m, "GF2: a non-zero unused slot");

    // Pages written in 2 planes, the footer saying 1 (the same page count).
    let mut t = ref_table(
        &random_model(0x0038_0003, Shape::TenantEntityId, 400, 0, 0, true),
        &Table2Options {
            groups: cfg_co(0, 0),
            filter_millibits_per_key: 100_000,
        },
        ID,
        2,
    );
    assert_eq!(
        u32::from(t.footer.filter_planes) * t.footer.filter_pages_per_plane,
        2,
        "test bug: 2 planes take 2 pages"
    );
    t.footer.filter_planes = 1;
    t.footer.filter_pages_per_plane = 2;
    t.reencode_index_and_footer();
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "GF2: footer 1 plane, pages 2 planes",
    );
}

/// The flipped-byte sweep runs as this many tests (spot `i` in shard `i %
/// FLIP_SHARDS`), so the test threads share it.
const FLIP_SHARDS: usize = 4;

/// A byte flipped at five fixed offsets of every page and at random spots
/// (`GLUON_G3A_SEEDS`, default 2, 64 spots each): spots of shard `shard`.
fn a_flipped_byte_anywhere_is_corruption(shard: usize) {
    let (m, base) = base_mixed();
    let n = base.n_pages();
    let mut spots: Vec<(u32, usize)> = Vec::new();
    for p in 0..n {
        for at in [0usize, 0x47, 0xFE7, 0xFF4, 0xFFF] {
            spots.push((p, at));
        }
    }
    for seed in g3a_seeds(2) {
        let mut r = SimRng::new(seed ^ 0xF11F);
        for _ in 0..64 {
            spots.push((
                r.below(u64::from(n)) as u32,
                r.below(PAGE_SIZE as u64) as usize,
            ));
        }
    }
    let mut pages = base.pages.clone();
    for (p, at) in spots.into_iter().skip(shard).step_by(FLIP_SHARDS) {
        let bit = 1u8 << (at % 8);
        pages[p as usize][at] ^= bit;
        let what = format!("{} byte {at:#05x} flipped", section_of(&base, p));
        let (fs, path) = fs_with(&pages, &ID);
        for k in levels() {
            let r = no_panic(|| read_everything_at(&fs, &path, n, ID, k, &m))
                .unwrap_or_else(|e| panic!("{what}: level {}: panicked: {e}", k.level()));
            assert!(is_corruption(&r), "{what}: level {}: {r:?}", k.level());
        }
        pages[p as usize][at] ^= bit;
    }
}

#[test]
fn a_flipped_byte_anywhere_is_corruption_0() {
    a_flipped_byte_anywhere_is_corruption(0);
}

#[test]
fn a_flipped_byte_anywhere_is_corruption_1() {
    a_flipped_byte_anywhere_is_corruption(1);
}

#[test]
fn a_flipped_byte_anywhere_is_corruption_2() {
    a_flipped_byte_anywhere_is_corruption(2);
}

#[test]
fn a_flipped_byte_anywhere_is_corruption_3() {
    a_flipped_byte_anywhere_is_corruption(3);
}

// ─────────────── one broken rule per case ───────────────
//
// Each case below breaks exactly one rule and keeps every other check
// satisfied, so only the check for that rule stands between the table and
// a wrong answer. `assert_hostile` runs point reads on their own before any
// scan (`point_reads_against_model`), so a rule the scan happens to catch
// first must still be caught (or answered correctly) on the `get` path.

/// Recomputes, after a test moved index entries: `SAME_KEY` level-wide on
/// every level, each index page's `CONT_NEXT`, and every separator above
/// level 0 (its child's last entry), so that only the moved entries break
/// a rule.
fn relink(t: &mut RefTable) {
    for l in 0..t.levels.len() {
        if l > 0 {
            let lasts: Vec<(Vec<u8>, Seq)> = t.levels[l - 1]
                .iter()
                .map(|p| {
                    let e = p.entries.last().expect("an index page has entries");
                    (e.key.clone(), e.seq)
                })
                .collect();
            let mut g = 0;
            for p in t.levels[l].iter_mut() {
                for e in p.entries.iter_mut() {
                    e.key = lasts[g].0.clone();
                    e.seq = lasts[g].1;
                    g += 1;
                }
            }
            assert_eq!(g, lasts.len(), "test bug: level {l} entries and children");
        }
        let mut prev: Option<Vec<u8>> = None;
        for p in t.levels[l].iter_mut() {
            for e in p.entries.iter_mut() {
                e.same_key = prev.as_deref() == Some(e.key.as_slice());
                prev = Some(e.key.clone());
            }
        }
        let n = t.levels[l].len();
        for j in 0..n {
            let next_same = j + 1 < n && t.levels[l][j + 1].entries[0].same_key;
            t.levels[l][j].cont_next = next_same;
        }
    }
}

/// Restamps page `to` of `t` with its own position and reseals it.
fn restamp(t: &mut RefTable, to: u32) {
    put32(&mut t.pages[to as usize], 0xFF0, to);
    t.reseal(to);
}

/// `deep_model`'s long keys with inline values (`C` = 2,048): one-page
/// groups, three or so separators per index page, several levels.
fn deep_inline() -> (Model, RefTable) {
    let m = named::deep_model();
    let t = ref_table(&m, &topts_co(2048, 0), ID, 1);
    assert_eq!(
        t.footer.group_pages, t.footer.key_pages,
        "test bug: deep_inline has runs"
    );
    assert!(t.levels.len() >= 3, "test bug: {} levels", t.levels.len());
    (m, t)
}

/// Two key pages named by one level 0 page swapped, each restamped and
/// resealed. Their `run` and `front` agree with the level 0 entries that now
/// name them, so only the rule "a key page's last entry is its level 0
/// separator" (`table2.rs`, `check_against_level0`) stops a `get` from
/// searching the wrong page.
#[test]
fn hostile_key_pages_swapped_within_a_level0_page() {
    let (m, base) = base_inline();
    let refs = &base.region.refs;
    let i = (0..refs.len() - 1)
        .find(|&i| {
            refs[i].run == refs[i + 1].run
                && refs[i].front == refs[i + 1].front
                && level0_slot(&base, i).0 == level0_slot(&base, i + 1).0
        })
        .expect(
            "test bug: no two adjacent key pages with the same run and front on one level 0 page",
        );
    let (a, b) = (refs[i].page, refs[i + 1].page);
    let mut t = ref_table_like(&base);
    t.pages.swap(a as usize, b as usize);
    restamp(&mut t, a);
    restamp(&mut t, b);
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        &format!(
            "key pages {a} and {b} swapped within level 0 page {}",
            level0_slot(&base, i).0
        ),
    );
}

/// The last key page named by level 0 page `j` and the first
/// named by page `j + 1` swapped, together with their level 0 entries, so
/// that every key page matches its own separator and every index page is
/// in order by itself (separators above level 0 follow). Only the order
/// across level 0's pages (`check_level_links` on level 0)
/// catches it; without it the fence routes a `get` to the wrong page.
#[test]
fn hostile_groups_swapped_across_a_level0_page_boundary() {
    let (m, base) = deep_inline();
    let l0 = &base.levels[0];
    let j = (0..l0.len() - 1)
        .find(|&j| l0[j].entries.len() >= 2 && l0[j + 1].entries.len() >= 2)
        .expect("test bug: no two adjacent level 0 pages with two entries each");
    let i = l0[..=j].iter().map(|p| p.entries.len()).sum::<usize>() - 1;
    let mut t = ref_table_like(&base);
    let (a, b) = (t.region.refs[i].page, t.region.refs[i + 1].page);
    assert_eq!(b, a + 1, "test bug: a run between key pages {a} and {b}");
    t.pages.swap(a as usize, b as usize);
    restamp(&mut t, a);
    restamp(&mut t, b);
    let last = t.levels[0][j].entries.pop().unwrap();
    let first = std::mem::replace(&mut t.levels[0][j + 1].entries[0], last);
    t.levels[0][j].entries.push(first);
    relink(&mut t);
    t.reencode_index_and_footer();
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        &format!(
            "groups {i} and {} swapped across level 0 pages {j} and {}",
            i + 1,
            j + 1
        ),
    );
}

/// Many versions of one key across key pages (`CONT_NEXT`/`CONT_PREV`
/// pairs) between short keys, inline (`C` = `O` = 2,048).
fn base_versions() -> (Model, RefTable) {
    let mut rng = SimRng::new(0x0038_0C0C);
    let mut m = Model::default();
    for k in 0..200u64 {
        let len = rng.below(40) as usize;
        m.put(
            format!("a/{k:05}").as_bytes(),
            10 + k,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    for s in 0..400u64 {
        let len = 20 + rng.below(20) as usize;
        m.put(b"hot", 1000 + s, Kind::Value, &value_bytes(&mut rng, len));
    }
    for k in 0..200u64 {
        let len = rng.below(40) as usize;
        m.put(
            format!("z/{k:05}").as_bytes(),
            10 + k,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    let t = ref_table(&m, &topts_co(2048, 2048), ID, 1);
    (m, t)
}

/// A middle key page's `CONT_NEXT` cleared and the page resealed; the next page
/// keeps `CONT_PREV`. Every page is valid by itself; only the iterator's check
/// that `CONT_PREV` equals the previous page's `CONT_NEXT` catches it.
#[test]
fn hostile_cont_next_cleared_on_a_middle_key_page() {
    let (m, base) = base_versions();
    let refs = &base.region.refs;
    let i = (1..refs.len() - 1)
        .find(|&i| le16(&base.pages[refs[i].page as usize], 0x02) & CONT_NEXT != 0)
        .expect("test bug: no middle key page with CONT_NEXT");
    let p = refs[i].page;
    let mut t = ref_table_like(&base);
    let flags = le16(&t.pages[p as usize], 0x02) & !CONT_NEXT;
    put16(&mut t.pages[p as usize], 0x02, flags);
    t.reseal(p);
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        &format!("CONT_NEXT cleared on key page {p} (ordinal {i})"),
    );
}

/// A separator of a level 1 page lowered to its child's next-to-last entry and
/// the page resealed: still in order on its page and across pages, but not its
/// child's last entry (the separator check of `load_index`). Descent then
/// routes that child's last entry to the next child.
#[test]
fn hostile_upper_separator_changed() {
    let (base, _) = named::deep_index_table();
    let m = named::deep_model();
    let mut found = None;
    let mut g = 0usize;
    'pages: for (pj, p) in base.levels[1].iter().enumerate() {
        for e in 0..p.entries.len() {
            if e + 1 < p.entries.len() && base.levels[0][g].entries.len() >= 2 {
                found = Some((pj, e, g));
                break 'pages;
            }
            g += 1;
        }
    }
    let (pj, e, c) = found.expect("test bug: no level 1 separator to lower");
    let mut t = ref_table_like(&base);
    let child = &t.levels[0][c].entries;
    let lower = child[child.len() - 2].clone();
    let sep = &mut t.levels[1][pj].entries[e];
    sep.key = lower.key;
    sep.seq = lower.seq;
    t.reencode_index_and_footer();
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        &format!("level 1 page {pj}: separator {e} lowered below its child's last entry"),
    );
}

/// The footer's `largest` is the second largest key, with
/// `tcp_len` its common prefix with `smallest`: a valid footer by itself
/// that disagrees with index level 0's last key.
#[test]
fn hostile_footer_largest_disagrees_with_level0() {
    let (m, base) = base_mixed();
    let second = m.0.keys().rev().nth(1).expect("test bug: one key").clone();
    let mut t = ref_table_like(&base);
    assert!(second > t.footer.smallest, "test bug: largest at smallest");
    t.footer.tcp_len = common_prefix(&t.footer.smallest, &second) as u16;
    t.footer.largest = second;
    t.reencode_index_and_footer();
    parse_footer(&t.pages[t.footer_page() as usize], t.n_pages(), &ID)
        .unwrap_or_else(|e| panic!("test bug: the edited footer is not valid by itself: {e}"));
    assert_hostile(
        &t.pages,
        t.n_pages(),
        ID,
        &m,
        "footer largest is the second largest key",
    );
}

#[test]
fn descent_rejects_a_self_naming_index_page() {
    named::descent_rejects_a_self_naming_index_page();
}

#[test]
fn index_run_must_match_the_header() {
    named::index_run_must_match_the_header();
}
