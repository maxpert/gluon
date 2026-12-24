//! The footer of an interleaved table: flag bit 1 `ILV_TABLE`, `ilv_map_pages`
//! at `0xF4`, and `parse_footer`'s rules P1-P5 (named as in `verify::Rule`),
//! one hostile footer per clause, each `Corruption` and never a panic.
//!
//! The footers are the golden ILV table's (`ilv_map_util::golden`: 4 key
//! pages, 7 group pages, 1 filter page, 1 map page, 1 index page, 11 pages
//! in all), edited and resealed by the test. A fault in one field moves the
//! fields that tile after it, so each hostile footer breaks one clause.
//! `parse_footer` sees only the footer page and the object's page count.
//!
//! - **Accepted:** the golden footer (`ilv_map_pages` 1); `ilv_map_pages` =
//!   `key_pages` (P2's upper bound); an ILV footer with `HAS_RANGE_DELS`
//!   whose tiling counts both sections; `group_pages` = 65 × `key_pages`;
//!   `run_value_bytes` filling every value page.
//! - **P1:** bits 4, 5, 8 and 31, on an ILV and on a runs footer; the error text
//!   says "above bit 3".
//! - **P2:** the bit with `ilv_map_pages` 0 (tiled either way); the bit
//!   with `key_pages + 1`; the field without the bit (tiled either way); an
//!   entry-free footer with the bit, the field, or both. `FORM` without its
//!   value at `0x980`, the value without `FORM`, `SETTLED` without `FORM`;
//!   `SETTLED` with a point or range tombstone, or with a second version of a
//!   key; an entry-free footer with `FORM`.
//! - **P3:** `index_first` one page past the tiled position, `key_pages` pages
//!   past it, one page before it; `ilv_map_pages` 2 tiled for 1; the
//!   range-tombstone section or the map missing from the sum; `index_root`; the
//!   object's pages; and through `Table2::open`, a table with a page between
//!   its map and its index.
//! - **P4** on an ILV footer: `group_pages` > 65 × `key_pages`,
//!   `large_first` ≠ `group_pages`, `run_value_bytes` past the value pages
//!   or 0 with value pages, `inline_max` 2,049.
//! - **P5 and F10:** `0xE8..0xF4` and `0xF8..0x100` non-zero (with and
//!   without `HAS_RANGE_DELS`), and `0xC4..0xE8` non-zero without
//!   `HAS_RANGE_DELS` on an ILV footer as on a runs one. `0xE8` (`dict_first`),
//!   `0xEC` (`dict_pages`) and `0xF8..0x100` (`packed_raw_bytes`) are codec
//!   fields: on this codec-0 footer a non-zero byte there breaks F10
//!   (`codec_mask` = 0 implies them 0), not P5; `0xF2..0xF4` are reserved (P5).
//! - **Every byte:** each footer byte changed and resealed is `Ok` or
//!   `Corruption`; changed and not resealed, `Corruption`. Seeded
//!   multi-byte edits likewise.
//!
//! Run: `cargo test -p gluon-storage --release --test ilv_footer`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;

use ilv_map_util::*;
use ilv_page_util::{fmta_util, seed_of};

/// A footer payload and the page count of its object.
#[derive(Clone)]
struct F {
    raw: PageBuf,
    pages: u32,
}

impl F {
    fn golden() -> F {
        let t = golden();
        F {
            raw: t.footer_raw,
            pages: t.n_pages(),
        }
    }

    fn get(&self, at: usize) -> u32 {
        le32(&self.raw, at)
    }

    fn set(&mut self, at: usize, v: u32) -> &mut F {
        put32(&mut self.raw, at, v);
        self
    }

    fn set64(&mut self, at: usize, v: u64) -> &mut F {
        put64(&mut self.raw, at, v);
        self
    }

    fn byte(&mut self, at: usize, v: u8) -> &mut F {
        self.raw[at] = v;
        self
    }

    fn flags(&mut self, v: u32) -> &mut F {
        self.set(F_FLAGS, v)
    }

    /// Moves `index_first`, `index_root` and the object's pages by `d`.
    fn shift_index(&mut self, d: i64) -> &mut F {
        for at in [F_INDEX_FIRST, F_INDEX_ROOT] {
            let v = (i64::from(self.get(at)) + d) as u32;
            self.set(at, v);
        }
        self.pages = (i64::from(self.pages) + d) as u32;
        self
    }

    /// Moves every section after the group region by `d` pages (a new
    /// `group_pages`).
    fn shift_groups(&mut self, d: i64) -> &mut F {
        for at in [F_GROUP_PAGES, F_LARGE_FIRST, F_FILTER_FIRST] {
            let v = (i64::from(self.get(at)) + d) as u32;
            self.set(at, v);
        }
        self.shift_index(d)
    }

    /// The same table as a runs footer: bit 1 clear, `0xF4` zero, the
    /// index one page earlier.
    fn as_runs(&mut self) -> &mut F {
        let flags = self.get(F_FLAGS) & !FLAG_ILV_TABLE;
        self.flags(flags).set(F_ILV_MAP_PAGES, 0).shift_index(-1)
    }

    fn sealed(&self) -> PageBuf {
        seal_footer(&self.raw, self.pages - 1)
    }

    fn parse(&self) -> Result<Footer, Error> {
        parse(&self.sealed(), self.pages)
    }
}

#[track_caller]
fn accept(f: &F, what: &str) -> Footer {
    f.parse()
        .unwrap_or_else(|e| panic!("{what}: a valid footer is rejected: {e}"))
}

#[track_caller]
fn reject(f: &F, what: &str) -> String {
    match f.parse() {
        Err(Error::Corruption(m)) => m,
        Err(e) => panic!("{what}: not Corruption: {e}"),
        Ok(_) => panic!("{what}: the hostile footer is accepted"),
    }
}

/// A valid range-tombstone block for `0xC4..0xE8`: 2 pages, 3 fragments,
/// 4 seqs, seqs 5..=9, 40 key bytes.
fn put_rd(f: &mut F) {
    f.set(F_RD_PAGES, 2)
        .set(0xC8, 3)
        .set(0xCC, 4)
        .set64(0xD0, 5)
        .set64(0xD8, 9)
        .set64(0xE0, 40);
}

// ───────────────────────────── accepted ─────────────────────────────

#[test]
fn the_golden_ilv_footer_parses() {
    let t = golden();
    let f = accept(&F::golden(), "golden");
    assert_eq!(f, t.footer, "the parsed footer");
    assert_eq!(f.ilv_map_pages, 1, "ilv_map_pages");
    // The bytes: bit 1 and the field.
    assert_eq!(le32(&t.footer_raw, F_FLAGS), FLAG_ILV_TABLE);
    assert_eq!(le32(&t.footer_raw, F_ILV_MAP_PAGES), 1);
}

#[test]
fn ilv_map_pages_up_to_key_pages_parses() {
    let mut f = F::golden();
    f.set(F_ILV_MAP_PAGES, 4).shift_index(3);
    assert_eq!(accept(&f, "ilv_map_pages = key_pages").ilv_map_pages, 4);
}

#[test]
fn an_ilv_footer_with_range_tombstones_tiles_both_sections() {
    let mut f = F::golden();
    f.flags(FLAG_ILV_TABLE | FLAG_HAS_RANGE_DELS);
    put_rd(&mut f);
    f.shift_index(2);
    let got = accept(&f, "ILV + HAS_RANGE_DELS");
    assert_eq!(got.ilv_map_pages, 1);
    assert_eq!(got.rd.map(|r| r.pages), Some(2));
    // Either section left out of the sum: P3.
    let mut g = f.clone();
    g.shift_index(-1);
    reject(&g, "P3: the map or the section missing from index_first");
    let mut g = f.clone();
    g.shift_index(-2);
    reject(&g, "P3: the section missing from index_first");
    // With both flags: 0xE8..0xF4 and 0xF8..0x100 stay zero (F10 for
    // the codec fields of this codec-0 footer, P5 for 0xF2..0xF4).
    for at in [0xE8usize, 0xF3, 0xF8, 0xFF] {
        let mut g = f.clone();
        g.byte(at, 1);
        let rule = if (0xF2..0xF4).contains(&at) {
            "P5"
        } else {
            "F10"
        };
        reject(&g, &format!("{rule} with HAS_RANGE_DELS: byte {at:#x}"));
    }
}

#[test]
fn p4_bounds_at_their_limits_parse_on_an_ilv_footer() {
    let mut f = F::golden();
    f.shift_groups(65 * 4 - 7);
    accept(&f, "group_pages = 65 x key_pages");
    let mut f = F::golden();
    f.set64(F_RUN_BYTES, 3 * 4096).set64(0xA0, 20_000);
    accept(&f, "run_value_bytes = every value page");
    let mut f = F::golden();
    put16(&mut f.raw, F_INLINE_MAX, 2048);
    accept(&f, "inline_max 2,048");
}

// ───────────────────────────── P1 ─────────────────────────────

/// A flag above bit 3 is a newer build's.
#[test]
fn p1_no_flag_bit_above_bit_3() {
    for bit in [4u32, 5, 8, 31] {
        for runs in [false, true] {
            let mut f = F::golden();
            if runs {
                f.as_runs();
            }
            let flags = f.get(F_FLAGS) | (1 << bit);
            f.flags(flags);
            let what = format!(
                "P1: bit {bit} on a{} footer",
                if runs { " runs" } else { "n ILV" }
            );
            match f.parse() {
                Err(e) => fmta_util::check_refusal(&e, true, &what),
                Ok(_) => panic!("{what}: accepted"),
            }
        }
    }
}

// ───────────────────────────── P2 ─────────────────────────────

#[test]
fn p2_the_bit_needs_1_to_key_pages_map_pages() {
    let mut f = F::golden();
    f.set(F_ILV_MAP_PAGES, 0);
    reject(&f, "P2: ILV_TABLE with ilv_map_pages 0, tiled for 1");
    let mut f = F::golden();
    f.set(F_ILV_MAP_PAGES, 0).shift_index(-1);
    reject(&f, "P2: ILV_TABLE with ilv_map_pages 0, tiled for 0");
    let mut f = F::golden();
    f.set(F_ILV_MAP_PAGES, 5).shift_index(4);
    reject(&f, "P2: ilv_map_pages = key_pages + 1, tiled");
    let mut f = F::golden();
    f.set(F_ILV_MAP_PAGES, u32::MAX);
    reject(&f, "P2: ilv_map_pages u32::MAX");
}

#[test]
fn p2_the_field_is_0_without_the_bit() {
    let mut f = F::golden();
    let flags = f.get(F_FLAGS) & !FLAG_ILV_TABLE;
    f.flags(flags);
    reject(&f, "P2: ilv_map_pages 1 without ILV_TABLE, tiled for 1");
    let mut f = F::golden();
    f.as_runs();
    accept(&f, "control: the runs footer");
    f.set(F_ILV_MAP_PAGES, 1);
    reject(&f, "P2: ilv_map_pages 1 without ILV_TABLE, tiled for 0");
    let mut f = F::golden();
    f.as_runs().set(F_ILV_MAP_PAGES, 0x0100_0000);
    reject(&f, "P2: 0xF7 non-zero without ILV_TABLE");
}

/// An entry-free footer (range tombstones only): 2 section
/// pages, then the footer.
fn entry_free() -> F {
    let t = golden();
    let mut f = t.footer.clone();
    f.key_pages = 0;
    f.group_pages = 0;
    f.large_first = 0;
    f.large_pages = 0;
    f.filter_first = 0;
    f.filter_pages_per_plane = 0;
    f.filter_blocks = 0;
    f.filter_millibits_per_key = 0;
    f.filter_planes = 0;
    f.index_levels = 0;
    f.index_first = 2;
    f.index_pages = 0;
    f.index_root = 0;
    f.entries = 0;
    f.distinct_keys = 0;
    f.tombstones = 0;
    f.min_seq = 0;
    f.max_seq = 0;
    f.raw_key_bytes = 0;
    f.raw_value_bytes = 0;
    f.tcp_len = 0;
    f.run_value_bytes = 0;
    f.smallest = Vec::new();
    f.largest = Vec::new();
    f.rd = Some(FooterRd {
        pages: 2,
        fragments: 3,
        seqs: 4,
        min_seq: 5,
        max_seq: 9,
        key_bytes: 40,
    });
    f.ilv_map_pages = 0;
    let mut raw = g3a_util::reference::encode_footer_raw(&f);
    // The reference writes filter_hash 1; an entry-free footer has 0.
    raw[0x61] = 0;
    F { raw, pages: 3 }
}

#[test]
fn p2_an_entry_free_footer_never_has_the_bit_or_the_field() {
    let f = entry_free();
    let got = accept(&f, "control: the entry-free footer");
    assert_eq!(got.ilv_map_pages, 0);
    let mut g = f.clone();
    g.flags(FLAG_HAS_RANGE_DELS | FLAG_ILV_TABLE);
    reject(&g, "P2: entry-free with ILV_TABLE");
    let mut g = f.clone();
    g.set(F_ILV_MAP_PAGES, 1);
    reject(&g, "P2: entry-free with ilv_map_pages 1");
    let mut g = f.clone();
    g.flags(FLAG_HAS_RANGE_DELS | FLAG_ILV_TABLE)
        .set(F_ILV_MAP_PAGES, 1)
        .set(F_INDEX_FIRST, 3);
    g.pages = 4;
    reject(
        &g,
        "P2: entry-free with the bit, the field and a map page tiled in",
    );
}

/// Flag bits 2 and 3, and the value that goes with `FORM`.
const FLAG_FORM: u32 = 4;
const FLAG_SETTLED: u32 = 8;
const F_FORM: usize = 0x980;
const F_DISTINCT: usize = 0x78;
const F_TOMBSTONES: usize = 0x80;

/// `f` with `bits` added to its flags and `id` at `0x980`.
fn with_form(f: &F, bits: u32, id: u64) -> F {
    let mut g = f.clone();
    let flags = g.get(F_FLAGS) | bits;
    g.flags(flags).set64(F_FORM, id);
    g
}

/// The golden footer with no tombstone: one version per key, so it may be
/// `SETTLED`.
fn clean() -> F {
    let mut f = F::golden();
    f.set64(F_TOMBSTONES, 0);
    let got = accept(&with_form(&f, FLAG_FORM | FLAG_SETTLED, 7), "control");
    assert_eq!(
        got.distinct_keys, got.entries,
        "fixture: one version per key"
    );
    assert!(got.form.settled && got.form.id == 7, "{:?}", got.form);
    f
}

#[test]
fn p2_form_goes_with_its_value_and_settled_with_form() {
    let f = clean();
    let got = accept(&with_form(&f, FLAG_FORM, u64::MAX), "control: FORM");
    assert!(!got.form.settled && got.form.id == u64::MAX);
    reject(&with_form(&f, FLAG_FORM, 0), "P2: FORM with 0 at 0x980");
    for id in [1, 1 << 63] {
        reject(&with_form(&f, 0, id), "P2: a value at 0x980 without FORM");
        reject(
            &with_form(&f, FLAG_SETTLED, id),
            "P2: SETTLED and a value without FORM",
        );
    }
    reject(&with_form(&f, FLAG_SETTLED, 0), "P2: SETTLED without FORM");
}

#[test]
fn p2_a_settled_table_has_no_tombstone() {
    let mut f = clean();
    f.set64(F_TOMBSTONES, 1);
    accept(&with_form(&f, FLAG_FORM, 7), "control: FORM, a tombstone");
    reject(
        &with_form(&f, FLAG_FORM | FLAG_SETTLED, 7),
        "P2: SETTLED with a tombstone",
    );
    let mut f = clean();
    put_rd(&mut f);
    f.shift_index(2);
    let bits = FLAG_HAS_RANGE_DELS | FLAG_FORM;
    accept(&with_form(&f, bits, 7), "control: FORM, range tombstones");
    reject(
        &with_form(&f, bits | FLAG_SETTLED, 7),
        "P2: SETTLED with range tombstones",
    );
}

#[test]
fn p2_a_settled_table_has_one_version_per_key() {
    let mut f = clean();
    let entries = le64(&f.raw, F_ENTRIES);
    f.set64(F_DISTINCT, entries - 1);
    accept(&with_form(&f, FLAG_FORM, 7), "control: FORM, two versions");
    reject(
        &with_form(&f, FLAG_FORM | FLAG_SETTLED, 7),
        "P2: SETTLED with a second version of a key",
    );
}

#[test]
fn p2_an_entry_free_footer_never_has_form() {
    let f = entry_free();
    accept(&f, "control: the entry-free footer");
    reject(&with_form(&f, FLAG_FORM, 7), "P2: entry-free with FORM");
}

// ───────────────────────────── P3 ─────────────────────────────

#[test]
fn p3_the_tiling_is_an_equality() {
    // `index_first` up to `key_pages` pages late.
    for late in [1i64, 2, 4] {
        let mut f = F::golden();
        f.shift_index(late);
        reject(
            &f,
            &format!("P3: index_first {late} past the tiled position"),
        );
    }
    let mut f = F::golden();
    f.shift_index(-1);
    reject(&f, "P3: index_first one page before the tiled position");
    let mut f = F::golden();
    f.set(F_ILV_MAP_PAGES, 2);
    reject(&f, "P3: ilv_map_pages 2, index_first tiled for 1");
    let mut f = F::golden();
    let r = f.get(F_INDEX_ROOT);
    f.set(F_INDEX_ROOT, r + 1);
    reject(&f, "P3: index_root past index_first + index_pages - 1");
    // The object one page longer than the sections.
    let f = F::golden();
    let page = seal_footer(&f.raw, f.pages);
    match parse(&page, f.pages + 1) {
        Err(Error::Corruption(_)) => {}
        other => panic!("P3: the sections do not tile the object: {other:?}"),
    }
    // A runs footer: unchanged, an equality too.
    let mut f = F::golden();
    f.as_runs().shift_index(1);
    reject(&f, "P3: a runs footer's index_first one page late");
}

#[test]
fn p3_a_table_with_a_page_between_its_map_and_its_index_does_not_open() {
    let t = golden();
    let mut pages = t.pages.clone();
    let ix = t.footer.index_first as usize;
    assert_eq!(t.footer.index_pages, 1, "fixture: one index page");
    // The index page moves one page later, its trailer resealed there.
    let mut index = pages[ix];
    put32(&mut index, T_PAGE_NO, ix as u32 + 1);
    reseal(&mut index, &ID);
    pages.insert(ix, [0u8; PAGE]);
    pages[ix + 1] = index;
    let mut f = F {
        raw: t.footer_raw,
        pages: t.n_pages(),
    };
    f.shift_index(1);
    let last = pages.len() - 1;
    pages[last] = f.sealed();
    assert_eq!(pages.len() as u32, f.pages);
    open_corrupt(&pages, "P3: a gap page, through Table2::open");
}

// ───────────────────────────── P4 ─────────────────────────────

#[test]
fn p4_every_existing_bound_holds_on_an_ilv_footer() {
    let mut f = F::golden();
    f.shift_groups(65 * 4 + 1 - 7);
    reject(&f, "P4: group_pages = 65 x key_pages + 1");
    let mut f = F::golden();
    let g = f.get(F_GROUP_PAGES);
    f.set(F_KEY_PAGES, g + 1);
    reject(&f, "P4: key_pages above group_pages");
    let mut f = F::golden();
    let lf = f.get(F_LARGE_FIRST);
    f.set(F_LARGE_FIRST, lf + 1);
    reject(&f, "P4: large_first is not group_pages");
    let mut f = F::golden();
    f.set64(F_RUN_BYTES, 3 * 4096 + 1).set64(0xA0, 20_000);
    reject(&f, "P4: run_value_bytes past the value pages");
    let mut f = F::golden();
    f.set64(F_RUN_BYTES, 0);
    reject(&f, "P4: run_value_bytes 0 with value pages");
    let mut f = F::golden();
    put16(&mut f.raw, F_INLINE_MAX, 2049);
    reject(&f, "P4: inline_max 2,049");
}

// ───────────────────────────── P5 and F10 ─────────────────────────────

/// `0xF2` and `0xF3` are reserved (P5); `0xE8`, `0xEC`, `0xF8`, `0xFB` and
/// `0xFF` are codec fields of this codec-0 footer (F10).
#[test]
fn p5_reserved_bytes_stay_zero_on_an_ilv_footer() {
    for at in [0xE8usize, 0xEC, 0xF2, 0xF3, 0xF8, 0xFB, 0xFF] {
        let mut f = F::golden();
        f.byte(at, 0x01);
        let rule = if (0xF2..0xF4).contains(&at) {
            "P5"
        } else {
            "F10"
        };
        reject(&f, &format!("{rule}: byte {at:#x} of an ILV footer"));
    }
}

#[test]
fn p5_range_tombstone_fields_stay_zero_without_the_flag() {
    for at in [0xC4usize, 0xC8, 0xD0, 0xE0, 0xE7] {
        for runs in [false, true] {
            let mut f = F::golden();
            if runs {
                f.as_runs();
                accept(&f, "control: the runs footer");
            }
            f.byte(at, 0x01);
            reject(
                &f,
                &format!(
                    "P5: byte {at:#x} without HAS_RANGE_DELS on a{} footer",
                    if runs { " runs" } else { "n ILV" }
                ),
            );
        }
    }
}

// ───────────────────────────── every byte ─────────────────────────────

fn never_panics(page: &PageBuf, pages: u32, what: &str) -> bool {
    match no_panic(|| parse_footer(page, pages, &ID)) {
        Ok(Ok(_)) => true,
        Ok(Err(e)) => {
            let newer = fmta_util::newer_footer(page, pages, ID.object_id, seed_of(&ID));
            fmta_util::check_refusal(&e, newer, what);
            false
        }
        Err(p) => panic!("{what}: parse_footer panicked: {p}"),
    }
}

#[test]
fn every_footer_byte_changed_is_never_a_panic() {
    let f = F::golden();
    let base = f.sealed();
    for at in 0..T_CHECKSUM {
        for v in [base[at] ^ 0xFF, 0x01] {
            let mut b = base;
            if b[at] == v {
                continue;
            }
            b[at] = v;
            let what = format!("byte {at:#05x} = {v:#04x}");
            assert!(
                !never_panics(&b, f.pages, &format!("{what}, not resealed")),
                "{what}, not resealed: accepted"
            );
            reseal(&mut b, &ID);
            never_panics(&b, f.pages, &format!("{what}, resealed"));
        }
    }
}

#[test]
fn seeded_footer_edits_are_never_a_panic() {
    let f = F::golden();
    for seed in seeds(400) {
        let mut rng = SimRng::new(0x0112_F00F ^ seed);
        let mut b = f.sealed();
        // The fields an ILV footer adds and the ones that tile, then any.
        let hot = [
            F_FLAGS,
            F_ILV_MAP_PAGES,
            F_INDEX_FIRST,
            F_INDEX_ROOT,
            F_KEY_PAGES,
            F_ENTRIES,
        ];
        for _ in 0..1 + rng.below(4) {
            let at = if rng.chance(2, 3) {
                hot[rng.below(hot.len() as u64) as usize] + rng.below(4) as usize
            } else {
                rng.below(PAYLOAD_END as u64) as usize
            };
            b[at] = rng.next_u64() as u8;
        }
        reseal(&mut b, &ID);
        let pages = if rng.chance(1, 8) {
            f.pages + rng.below(3) as u32
        } else {
            f.pages
        };
        never_panics(&b, pages, &format!("seed {seed} (GLUON_ILV2_SEED={seed})"));
    }
}
