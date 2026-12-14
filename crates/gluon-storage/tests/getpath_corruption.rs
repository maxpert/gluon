//! Slice 047, acceptance 2 (**corruption still caught**), through
//! `Db::get`.
//!
//! - **One flipped bit per region** of a key page
//!   ([`every_region_of_a_key_page_flipped_is_corruption`]): trailer,
//!   header, section gaps, hints, groups (heads, `kend`, kinds), seq
//!   column, `vend`, key heap, value heap and tags, unresealed (K1 catches
//!   them); then resealed flips of every entry's tag, a hint, `n` and the
//!   zero gaps, which the rules past K1 must catch. For each, on three key
//!   pages, with the cache off and on: the `get` is `Corruption`, the bad
//!   page is not resident (the cache's entries do not grow), a following
//!   good `get` is right, and a repeat `get` of the bad page fails again.
//! - **Checksum-valid forged pages** (`getpath_util::forge`, slice 042's
//!   `g42_hostile` constructions on an engine table): a wrong tag, the
//!   last entry not level 0's separator in key and in seq alone, broken
//!   tie order, `kend` past the key heap
//!   ([`forged_pages_fail_every_time`], [`forged_separators_are_corruption`]).
//!
//! The pages are replaced under the open store by `getpath_util::SwapFs`
//! before any read of them. `g42_hostile`, `g42_differential`,
//! `g42_direct`, `g5_corruption` and `getcpu_corruption` stay as they are
//! and must stay green.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test getpath_corruption`.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;
mod getpath_util;

use getcpu_util::{Flip, key_hdr, key_page_flips, reseal};
use getpath_util::named::{self, expect_corruption, expect_value, key_in, v_store};
use getpath_util::{PathStore, show};

/// Flips of the zero gaps between and after the sections: the tail after
/// the last section and, when there is one, the padding after the key
/// heap. Unresealed and resealed.
fn gap_flips(page: &[u8]) -> Vec<Flip> {
    let h = key_hdr(page);
    let end = if h.rhash_off > 0 {
        h.rhash_off + 8 * h.run_pages
    } else {
        h.vheap_off + h.vheap_len
    };
    let mut out = Vec::new();
    if end < 0xFE8 {
        for resealed in [false, true] {
            out.push(Flip {
                region: format!(
                    "section gap (tail){}",
                    if resealed { " (resealed)" } else { "" }
                ),
                at: 0xFE7,
                mask: 0x02,
                resealed,
            });
        }
    }
    let kheap_end = h.kheap_off + h.kheap_len;
    if kheap_end < h.vheap_off {
        out.push(Flip {
            region: "section gap (after the key heap) (resealed)".into(),
            at: kheap_end,
            mask: 0x01,
            resealed: true,
        });
    }
    out
}

/// One flip of key page `p` of `s` under an open store: the checks of the
/// module docs, with a cache of `cache` bytes.
fn one_flip(s: &PathStore, o: u32, flip: &Flip, cache: u64, good: &[u8]) {
    let p = s.key_page(o);
    let ctx = format!(
        "{}: key page {p} (group {o}), {} (byte {} ^ {:#04x}), cache {cache} B",
        s.name, flip.region, flip.at, flip.mask
    );
    let mut bad = s.page(p);
    bad[flip.at] ^= flip.mask;
    if flip.resealed {
        reseal(&mut bad, s.seed);
    }
    let (db, swap) = s.open(g4_util::read_opts(cache), &ctx);
    swap.set_page(&s.path, p, &bad);
    let k = key_in(s, o);
    let entries = db.cache_entries();
    expect_corruption(&db, &k, &ctx);
    assert_eq!(
        db.cache_entries(),
        entries,
        "{ctx}: the bad page is resident after its get"
    );
    expect_value(
        s,
        &db,
        good,
        &format!("{ctx}: then a good get of {}", show(good)),
    );
    expect_corruption(&db, &k, &format!("{ctx}: the bad page again"));
    db.close().unwrap();
}

#[test]
fn every_region_of_a_key_page_flipped_is_corruption() {
    let s = v_store();
    let g = s.geo.groups();
    let mut cases = 0;
    for o in [1, g / 2, g - 3] {
        let page = s.page(s.key_page(o));
        let good = key_in(&s, (o + 5) % (g - 1));
        let mut flips = key_page_flips(&page);
        flips.extend(gap_flips(&page));
        for flip in &flips {
            for cache in [0u64, 8 << 20] {
                one_flip(&s, o, flip, cache, &good);
                cases += 1;
            }
        }
    }
    assert!(cases >= 150, "test bug: {cases} cases");
}

#[test]
fn forged_pages_fail_every_time() {
    named::forged_pages_fail_every_time();
}

#[test]
fn forged_separators_are_corruption() {
    named::forged_separators_are_corruption();
}

/// The same forgeries on a store with run values (groups with runs read
/// whole at the default gap): `Corruption` on every live key of the page.
#[test]
fn forged_pages_in_groups_with_runs_are_corruption() {
    let s = PathStore::build(
        "getpath mixed",
        &getpath_util::mixed_spec(1_000),
        0x0047_C0FF,
    );
    for (n, f) in getpath_util::FORGES.into_iter().enumerate() {
        let (o, bad) = getpath_util::forge_somewhere(&s, 2 + 5 * n as u32, f);
        let p = s.key_page(o);
        let ctx = format!(
            "{}: {f:?} on key page {p} (group {o}, run {})",
            s.name,
            s.geo.len[o as usize] - 1
        );
        let (db, swap) = s.open(g4_util::read_opts(8 << 20), &ctx);
        swap.set_page(&s.path, p, &bad);
        for k in s.live_keys_of(o) {
            expect_corruption(&db, &k, &ctx);
        }
        db.close().unwrap();
    }
}
