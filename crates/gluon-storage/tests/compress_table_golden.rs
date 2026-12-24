//! The table footer's codec fields, the dictionary region and its tiling, the `Dict` loader, the
//! library builder API, and hostile footers F10-F17. The interface under test is listed in
//! `tests/compress_page_util/mod.rs`.
//!
//! **The assembler.** [`assemble`] writes a whole runs table from the format's definition alone:
//! key pages and runs from the independent encoder (`tests/compress_page_util`), the dictionary
//! region (the dictionary's bytes zero-padded to whole pages, no trailers) at `group_pages +
//! large_pages`, then the reference filter and index (`tests/g3a_util/reference.rs`) from
//! `filter_first = group + large + dict_pages` (F12), then the reference footer with the codec
//! fields written here: `0xE8` `dict_first`, `0xEC` `dict_pages`, `0xF0` `dict_count`, `0xF1`
//! `codec_mask`, `0xF8` `packed_raw_bytes`, and from `0x900` the directory `{ u64 dict_id, u32
//! first, u32 len }`. The totals count stored bytes (F15): `raw_value_bytes` is the sum of the
//! values as the table holds them, `run_value_bytes` the sum of the `rend` steps.
//!
//! **The golden** `tests/golden/gtb2/cb-dict.txt`: the page hashes of [`golden`] (3 key pages,
//! kinds 0-2 and 4-5, a 4,000 B dictionary: one region page with a zero tail). Written once by
//! `GLUON_BLESS=1 cargo test -p gluon-storage --release --test compress_table_golden golden_table`
//! and never changed; its packed bytes are tied to the pinned simdlz revision.
//!
//! Fixture checks: the golden file matches the assembler, the fixture shapes, and the
//! builder-parity harness on a codec-0 twin (so a failing parity test points at the builder, not at
//! the harness).

mod compress_page_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;

use std::collections::BTreeSet;

use compress_page_util::*;
use g3a_util::reference as gref;
use gluon_storage::key::Kind;
use gluon_storage::page::GroupRef;
use gluon_storage::table2::{
    DictEntry, Footer, FooterCodec, MemSink, Table2Builder, Table2Options,
};
use ilv_map_util::{
    MILLIBITS, check_golden, default_blocks, filter_blocks, fs_with, hash_list, le64, open_at,
    open_ok, parse, seal_footer, to_pages,
};

const C: usize = 512;
const O: usize = 0;
const F_GROUP_PAGES: usize = 0x38;
const F_LARGE_FIRST: usize = 0x3C;
const F_LARGE_PAGES: usize = 0x40;
const F_FILTER_FIRST: usize = 0x50;
const F_LARGE_BYTES: usize = 0xB8;
const F_INDEX_FIRST: usize = 0x64;
const F_INDEX_ROOT: usize = 0x6C;
const F_ENTRIES: usize = 0x70;
const F_DICT_FIRST: usize = 0xE8;
const F_DICT_PAGES: usize = 0xEC;
const F_DICT_COUNT: usize = 0xF0;
const F_CODEC_MASK: usize = 0xF1;
const F_ILV_MAP_PAGES: usize = 0xF4;
const F_PACKED_RAW: usize = 0xF8;
const F_DIR: usize = 0x900;

// ───────────────────────────── the assembler ─────────────────────────────

/// One entry and, for a packed one, its raw value.
type Row = (Ent, Option<Vec<u8>>);

#[derive(Debug, Clone)]
struct Built {
    pages: Vec<PageBuf>,
    footer: Footer,
    footer_raw: PageBuf,
    specs: Vec<PageSpec>,
    dict: Option<Vec<u8>>,
    rows: Vec<Row>,
}

impl Built {
    fn n(&self) -> u32 {
        self.pages.len() as u32
    }
}

fn put_codec(b: &mut PageBuf, c: &FooterCodec) {
    put32(b, F_DICT_FIRST, c.dict_first);
    put32(b, F_DICT_PAGES, c.dict_pages);
    b[F_DICT_COUNT] = c.dicts.len() as u8;
    b[F_CODEC_MASK] = c.codec_mask;
    put64(b, F_PACKED_RAW, c.packed_raw_bytes);
    for (i, d) in c.dicts.iter().enumerate() {
        let at = F_DIR + 16 * i;
        put64(b, at, d.dict_id);
        put32(b, at + 8, d.first);
        put32(b, at + 12, d.len);
    }
}

/// See the module doc. `key_pages` partition the entries into key pages
/// (each a runs page at the next free page); `dict` is slot 1's
/// dictionary, which every key page with a packed value names.
fn assemble(key_pages: &[Vec<Row>], dict: Option<&[u8]>) -> Built {
    let mut pages: Vec<PageBuf> = Vec::new();
    let mut specs = Vec::new();
    let mut refs = Vec::new();
    let mut rows: Vec<Row> = Vec::new();
    for kp in key_pages {
        let es: Vec<Ent> = kp.iter().map(|(e, _)| e.clone()).collect();
        let mut s = PageSpec::runs(pages.len() as u32, es);
        if let Some(d) = dict {
            s = s.with_dict(1, dict_id_of(d));
        }
        let en = encode(&s);
        let last = s.entries.last().expect("a key page has entries");
        refs.push(GroupRef {
            page: s.page_no,
            run: en.offs.run_pages as u8,
            front: en.offs.vheap_off.div_ceil(64) as u8,
            last_key: last.key.clone(),
            last_seq: last.seq,
        });
        pages.push(en.page);
        for (no, p) in &en.value_pages {
            assert_eq!(*no as usize, pages.len(), "assembler bug: run page order");
            pages.push(*p);
        }
        specs.push(s);
        rows.extend(kp.iter().cloned());
    }
    let group_pages = pages.len() as u32;
    // The dictionary region.
    let (dict_first, dict_pages) = match dict {
        Some(d) => {
            let n = d.len().div_ceil(PAGE);
            let mut region = d.to_vec();
            region.resize(n * PAGE, 0);
            for ch in region.chunks(PAGE) {
                pages.push(ch.try_into().unwrap());
            }
            (group_pages, n as u32)
        }
        None => (0, 0),
    };
    // The filter, the index.
    let keys: BTreeSet<Vec<u8>> = rows.iter().map(|(e, _)| e.key.clone()).collect();
    let nb = default_blocks(keys.len());
    let filter_first = group_pages + dict_pages;
    let fp = gref::encode_filter(&filter_blocks(&keys, nb), 1, filter_first, &ID);
    let ppp = fp.len() as u32;
    pages.extend(fp);
    let index_first = pages.len() as u32;
    let levels = gref::ref_index(&refs, &BuilderConfig::default(), index_first);
    for lv in &levels {
        for p in lv {
            assert_eq!(
                p.page_no as usize,
                pages.len(),
                "assembler bug: index order"
            );
            pages.push(gref::encode_index_page(p, &ID));
        }
    }
    let index_pages = pages.len() as u32 - index_first;
    // The footer.
    let es: Vec<&Ent> = rows.iter().map(|(e, _)| e).collect();
    let smallest = es[0].key.clone();
    let largest = es[es.len() - 1].key.clone();
    let any_packed = es.iter().any(|e| e.v.is_packed());
    let codec = FooterCodec {
        dict_first,
        dict_pages,
        codec_mask: if any_packed { 1 << 4 } else { 0 },
        packed_raw_bytes: rows
            .iter()
            .filter_map(|(_, r)| r.as_ref().map(|r| r.len() as u64))
            .sum(),
        dicts: dict
            .map(|d| {
                vec![DictEntry {
                    dict_id: dict_id_of(d),
                    first: 0,
                    len: d.len() as u32,
                }]
            })
            .unwrap_or_default(),
    };
    let footer = Footer {
        object_id: ID.object_id,
        nonce: ID.nonce,
        store_uuid: ID.store_uuid,
        origin_shard: ID.origin_shard,
        key_pages: specs.len() as u32,
        group_pages,
        large_first: group_pages,
        large_pages: 0,
        filter_first,
        filter_pages_per_plane: ppp,
        filter_blocks: nb,
        filter_millibits_per_key: MILLIBITS,
        filter_planes: 1,
        index_levels: levels.len() as u8,
        index_first,
        index_pages,
        index_root: index_first + index_pages - 1,
        entries: es.len() as u64,
        distinct_keys: keys.len() as u64,
        tombstones: es.iter().filter(|e| e.v == V::Tomb).count() as u64,
        min_seq: es.iter().map(|e| e.seq).min().unwrap(),
        max_seq: es.iter().map(|e| e.seq).max().unwrap(),
        raw_key_bytes: es.iter().map(|e| e.key.len() as u64).sum(),
        // F15: stored bytes.
        raw_value_bytes: es
            .iter()
            .map(|e| match &e.v {
                V::Large { len, .. } => u64::from(*len),
                v => v.stored().len() as u64,
            })
            .sum(),
        tcp_len: common_prefix(&smallest, &largest) as u16,
        run_value_bytes: es.iter().map(|e| e.v.run_bytes().len() as u64).sum(),
        large_value_bytes: 0,
        inline_max: C as u16,
        old_inline_max: O as u16,
        smallest,
        largest,
        rd: None,
        ilv_map_pages: 0,
        codec: codec.clone(),
        form: Default::default(),
    };
    let mut footer_raw = gref::encode_footer_raw(&footer);
    put_codec(&mut footer_raw, &codec);
    let fno = pages.len() as u32;
    pages.push(seal_footer(&footer_raw, fno));
    Built {
        pages,
        footer,
        footer_raw,
        specs,
        dict: dict.map(<[u8]>::to_vec),
        rows,
    }
}

// ───────────────────────────── fixtures ─────────────────────────────

/// Builds rows; a packed value is placed by its stored length against
/// `C` (or `O` for an older version).
struct R {
    g: Mix,
    dict: Option<Vec<u8>>,
}

impl R {
    fn inline(&mut self, key: &[u8], seq: u64, len: usize) -> Row {
        (ent(key, seq, V::Inline(text(&mut self.g, len))), None)
    }

    fn run(&mut self, key: &[u8], seq: u64, len: usize) -> Row {
        (ent(key, seq, V::Run(self.g.bytes(len))), None)
    }

    fn tomb(&mut self, key: &[u8], seq: u64) -> Row {
        (ent(key, seq, V::Tomb), None)
    }

    fn packed(&mut self, key: &[u8], seq: u64, same: bool, raw: Vec<u8>) -> Row {
        let st = pack(&raw, self.dict.as_deref());
        let lim = if same { O } else { C };
        let v = if st.len() <= lim {
            V::Packed(st)
        } else {
            V::PackedRun(st)
        };
        let mut e = ent(key, seq, v);
        e.same_key = same;
        (e, Some(raw))
    }

    fn small(&mut self, key: &[u8], seq: u64, raw_len: usize, head: usize) -> Row {
        let mut raw = text(&mut self.g, head);
        raw.extend(repetitive(raw_len - head));
        self.packed(key, seq, false, raw)
    }

    fn large(&mut self, key: &[u8], seq: u64, same: bool, raw_len: usize, noise: usize) -> Row {
        let mut raw = self.g.bytes(noise);
        raw.extend(text(&mut self.g, raw_len - noise));
        self.packed(key, seq, same, raw)
    }
}

/// The golden table's key pages, `(C, O)` = (512, 0), with `dict`:
///
/// ```text
/// K0  inline 100, kind 2 (raw 1,500), kind 5 (raw 20,000), tombstone
/// K1  run 3,000, kind 2, inline 30, kind 5 (an older version, short)
/// K2  inline 600-text packed (kind 2), kind 5 (raw 65,536), FF FF FF FF key (kind 2)
/// ```
fn golden_rows(dict: Option<Vec<u8>>) -> Vec<Vec<Row>> {
    let mut r = R {
        g: Mix(0xCB_7AB1),
        dict,
    };
    let k0 = vec![
        r.inline(b"cb/t/a00", 500, 100),
        r.small(b"cb/t/a01", 501, 1500, 100),
        r.large(b"cb/t/a02", 502, false, 20_000, 800),
        r.tomb(b"cb/t/a03", 503),
    ];
    let mut k1 = vec![
        r.run(b"cb/t/b00", 504, 3000),
        r.small(b"cb/t/b01", 505, 900, 60),
        r.inline(b"cb/t/b02", 507, 30),
    ];
    let mut raw = text(&mut r.g, 30);
    raw.extend(repetitive(200));
    k1.push(r.packed(b"cb/t/b02", 506, true, raw));
    let k2 = vec![
        r.small(b"cb/t/c00", 508, 600, 50),
        r.large(b"cb/t/c01", 509, false, 65_536, 3000),
        r.small(&[0xFF; 4], 510, 1200, 40),
    ];
    vec![k0, k1, k2]
}

fn golden() -> Built {
    let d = dict_bytes();
    assemble(&golden_rows(Some(d.clone())), Some(&d))
}

fn section(t: &Built, p: u32) -> String {
    let f = &t.footer;
    let keys: Vec<u32> = t.specs.iter().map(|s| s.page_no).collect();
    if keys.contains(&p) {
        format!("key page {p}")
    } else if p < f.group_pages {
        format!("run page {p}")
    } else if p < f.filter_first {
        format!("dictionary page {}", p - f.codec.dict_first)
    } else if p < f.index_first {
        format!("filter page {p}")
    } else if p < t.n() - 1 {
        format!("index page {p}")
    } else {
        "footer".to_string()
    }
}

/// The assembler's bytes equal the frozen file.
#[test]
fn golden_table_matches_the_frozen_file() {
    let t = golden();
    let header = format!(
        "case cb-dict (C, O) = ({C}, {O}) key_pages={} group_pages={} dict_first={} dict_pages={} \
         dict_id={:016x} dict_len={} packed_raw_bytes={} codec_mask={:#x} filter_first={} \
         index_first={} pages={} (simdlz 5408990)",
        t.footer.key_pages,
        t.footer.group_pages,
        t.footer.codec.dict_first,
        t.footer.codec.dict_pages,
        t.footer.codec.dicts[0].dict_id,
        t.footer.codec.dicts[0].len,
        t.footer.codec.packed_raw_bytes,
        t.footer.codec.codec_mask,
        t.footer.filter_first,
        t.footer.index_first,
        t.n()
    );
    let text = hash_list(&header, &t.pages, |p| section(&t, p));
    check_golden("cb-dict.txt", text.as_bytes());
}

/// The fixture has the shape the doc lists.
#[test]
fn golden_table_shape() {
    let t = golden();
    let f = &t.footer;
    let kinds: Vec<Vec<u8>> = t
        .specs
        .iter()
        .map(|s| s.entries.iter().map(|e| e.v.code()).collect())
        .collect();
    assert_eq!(
        kinds,
        vec![vec![0, 2, 5, 1], vec![4, 2, 0, 5], vec![2, 5, 2]],
        "kinds"
    );
    assert_eq!(f.key_pages, 3, "key pages");
    assert_eq!(
        (f.codec.dict_first, f.codec.dict_pages),
        (f.group_pages, 1),
        "region"
    );
    assert_eq!(f.filter_first, f.group_pages + 1, "F12 tiling");
    assert_eq!(
        t.footer_raw[F_ILV_MAP_PAGES..F_ILV_MAP_PAGES + 4],
        [0; 4],
        "0xF4 is `ilv_map_pages`"
    );
    let region = &t.pages[f.group_pages as usize];
    let d = t.dict.as_ref().unwrap();
    assert_eq!(
        &region[..d.len()],
        d.as_slice(),
        "the region holds the bytes"
    );
    assert!(region[d.len()..].iter().all(|&b| b == 0), "a zero tail");
    assert!(f.codec.packed_raw_bytes > 0);
    check_format_bytes(&t.pages);
}

/// The bytes that name the format in a runs table whose key pages all hold a
/// packed value: footer version 3, the codec bit 4 alone, codec byte 4 on
/// every key page and 0 on every other sealed page, and zeros in the
/// footer's reserved 0x44..0x50.
#[track_caller]
fn check_format_bytes(pages: &[PageBuf]) {
    let f = pages.last().expect("a footer");
    assert_eq!(le32(f, 0x08), 3, "the footer version");
    assert_eq!(f[F_CODEC_MASK], 1 << 4, "codec_mask");
    assert_eq!(f[0x44..0x50], [0; 12], "footer bytes 0x44..0x50");
    let mut key_pages = 0;
    for (p, b) in pages.iter().enumerate() {
        let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&b[..0xFF8], seed_of(&ID));
        if sum != le64(b, 0xFF8) {
            continue;
        }
        let key_page = b[0xFF4] == 1;
        key_pages += u32::from(key_page);
        assert_eq!(b[T_CODEC], if key_page { 4 } else { 0 }, "page {p}: codec");
    }
    assert_eq!(key_pages, le32(f, 0x34), "fixture: key pages seen");
}

// ───────────────────────────── open ─────────────────────────────

/// The golden table opens at every level; its parsed footer is the assembler's (codec fields and
/// stored totals included); its context carries the codec fields (F1, F4); its key pages parse
/// under it; and `load_dict(1)` returns the dictionary.
#[test]
fn the_golden_table_opens_and_loads_its_dictionary() {
    let t = golden();
    let path = ilv_map_util::golden_path("cb-dict.txt");
    assert!(
        path.exists(),
        "the golden file is missing; GLUON_BLESS=1 writes it"
    );
    let tb = open_ok(&t.pages, "cb-dict");
    assert_eq!(*tb.footer(), t.footer, "the parsed footer");
    let cx = tb.context();
    assert_eq!(
        cx.codec,
        codec_one(dict_id_of(t.dict.as_ref().unwrap())),
        "context().codec"
    );
    for s in &t.specs {
        parse_key_page(&t.pages[s.page_no as usize], s.page_no, &cx)
            .unwrap_or_else(|e| panic!("key page {}: {e}", s.page_no));
    }
    let d = tb.load_dict(1).expect("load_dict(1)");
    assert_eq!(
        d.as_bytes(),
        t.dict.as_ref().unwrap().as_slice(),
        "the dictionary"
    );
    // The packed values decode with it.
    let mut dec = ValueDecoder::new(&d).expect("decoder");
    for (i, (e, raw)) in t.rows.iter().enumerate() {
        let Some(raw) = raw else { continue };
        let mut out = Vec::new();
        dec.unpack_into(&e.v.stored(), &mut out)
            .unwrap_or_else(|err| panic!("row {i}: {err}"));
        assert!(out == *raw, "row {i}: decoded bytes");
    }
}

/// `load_dict` takes slots `1..=dict_count` only.
#[test]
fn load_dict_slot_range() {
    let t = golden();
    let tb = open_ok(&t.pages, "cb-dict");
    for slot in [0u16, 2, 8, 9, u16::MAX] {
        let r = no_panic(|| tb.load_dict(slot).map(|_| ()))
            .unwrap_or_else(|p| panic!("load_dict({slot}) panicked: {p}"));
        assert!(r.is_err(), "load_dict({slot}): {r:?}");
    }
}

/// F14 (at load): a flipped byte of the dictionary, or a non-zero byte of
/// its page tail, fails the load with `Corruption`, never a panic. (The
/// table may refuse to open instead, if the implementation loads at open;
/// it must not hand out the dictionary.)
#[test]
fn f14_dictionary_corruption_at_load() {
    let t = golden();
    // Control: the clean table opens and loads its dictionary.
    let tb = open_ok(&t.pages, "control");
    tb.load_dict(1).expect("control: load_dict(1)");
    let rp = t.footer.codec.dict_first as usize;
    let len = t.dict.as_ref().unwrap().len();
    let mut spots = vec![0usize, 1, len / 2, len - 1, len, len + 1, PAGE - 1];
    spots.dedup();
    for at in spots {
        for v in [0x01u8, 0x80] {
            let mut pages = t.pages.clone();
            pages[rp][at] ^= v;
            let what = format!("region byte {at} ^ {v:#x}");
            match open_at(&pages, gluon_simd::kernels()) {
                Err(Error::Corruption(_)) => {}
                Err(e) => panic!("{what}: open: not Corruption: {e}"),
                Ok(tb) => {
                    let r = no_panic(|| tb.load_dict(1).map(|_| ()))
                        .unwrap_or_else(|p| panic!("{what}: load_dict panicked: {p}"));
                    assert!(
                        matches!(r, Err(Error::Corruption(_))),
                        "{what}: load_dict: {r:?}"
                    );
                }
            }
        }
    }
}

/// F13 at 65,535: a table whose dictionary is 65,535 B (16 region pages)
/// opens and loads it; the same footer with `len` 65,536 (still 16 pages)
/// is rejected.
#[test]
fn f13_len_65535_is_accepted_and_65536_rejected() {
    let d = text(&mut Mix(0xCB_FFFF), 65_535);
    let t = assemble(&golden_rows(Some(d.clone())), Some(&d));
    assert_eq!(t.footer.codec.dict_pages, 16, "fixture: 16 region pages");
    let tb = open_ok(&t.pages, "len 65,535");
    assert_eq!(tb.load_dict(1).expect("load").as_bytes(), d.as_slice());
    let mut f = Ft::of(&t);
    f.set(F_DIR + 12, 65_536);
    f.reject("len 65,536");
    let mut f = Ft::of(&t);
    f.set(F_DIR + 12, 65_537);
    f.reject("len 65,537");
}

// ───────────────────────────── the builder ─────────────────────────────

/// A one-key-page table for builder parity: kinds 0, 2, 1, 4, 5, 5 (older
/// version), 2 at an `FF` key.
fn parity_rows(dict: Option<Vec<u8>>) -> Vec<Row> {
    let mut r = R {
        g: Mix(0xCB_9A71),
        dict,
    };
    let mut v = vec![
        r.inline(b"cb/q/000", 50, 40),
        r.small(b"cb/q/001", 51, 1200, 90),
        r.tomb(b"cb/q/002", 52),
        r.run(b"cb/q/003", 53, 2000),
        r.large(b"cb/q/004", 55, false, 9000, 700),
    ];
    let mut raw = text(&mut r.g, 20);
    raw.extend(repetitive(300));
    v.push(r.packed(b"cb/q/004", 54, true, raw));
    v.push(r.small(&[0xFF; 6], 56, 700, 30));
    v
}

fn builder_options() -> Table2Options {
    Table2Options {
        groups: BuilderConfig {
            inline_max: C,
            old_inline_max: O,
            ..BuilderConfig::default()
        },
        ..Table2Options::default()
    }
}

/// `rows` through `Table2Builder`: `set_dictionary` (when `dict`), then
/// `add` or (packed) `add_packed`.
fn build(rows: &[Row], dict: Option<&[u8]>) -> (Vec<PageBuf>, Footer) {
    let mut b = Table2Builder::new(MemSink::default(), builder_options(), ID).expect("new");
    if let Some(d) = dict {
        b.set_dictionary(d).expect("set_dictionary");
    }
    for (i, (e, _)) in rows.iter().enumerate() {
        let r = match &e.v {
            V::Tomb => b.add(&e.key, e.seq, Kind::Tombstone, &[]),
            V::Inline(v) | V::Run(v) => b.add(&e.key, e.seq, Kind::Value, v),
            V::Packed(v) | V::PackedRun(v) => b.add_packed(&e.key, e.seq, v),
            V::Large { .. } => panic!("fixture: no large value"),
        };
        r.unwrap_or_else(|err| panic!("row {i}: {err}"));
    }
    let (sink, meta) = b.finish().expect("finish");
    (sink.pages, meta.footer)
}

fn plain_rows(rows: &[Row]) -> Vec<Row> {
    rows.iter()
        .map(|(e, _)| {
            let mut e = e.clone();
            e.v = match &e.v {
                V::Packed(v) => V::Inline(v.clone()),
                V::PackedRun(v) => V::Run(v.clone()),
                other => other.clone(),
            };
            (e, None)
        })
        .collect()
}

#[track_caller]
fn same_pages(got: &[PageBuf], want: &Built, what: &str) {
    assert_eq!(got.len(), want.pages.len(), "{what}: page count");
    for (p, (a, b)) in got.iter().zip(&want.pages).enumerate() {
        if a != b {
            let at = a.iter().zip(b).position(|(x, y)| x != y).unwrap();
            panic!(
                "{what}: page {p} ({}) differs at byte {at:#05x}",
                section(want, p as u32)
            );
        }
    }
}

/// The assembler and `Table2Builder` agree on the parity table's codec-0 twin (packed bytes stored
/// plain, no dictionary).
#[test]
fn parity_harness_matches_the_builder_on_the_codec_0_twin() {
    let rows = plain_rows(&parity_rows(Some(dict_bytes())));
    let want = assemble(std::slice::from_ref(&rows), None);
    let (got, footer) = build(&rows, None);
    same_pages(&got, &want, "codec-0 twin");
    assert_eq!(footer, want.footer, "codec-0 twin: footer");
}

/// `set_dictionary` and `add_packed` write the assembler's table byte for byte (the region before
/// the filter, the codec fields, stored totals F15, `packed_raw_bytes` F16), with and without a
/// dictionary.
#[test]
fn the_builder_writes_the_assembled_table() {
    for with_dict in [true, false] {
        let d = with_dict.then(dict_bytes);
        let rows = parity_rows(d.clone());
        let want = assemble(std::slice::from_ref(&rows), d.as_deref());
        let (got, footer) = build(&rows, d.as_deref());
        let what = format!("dict {with_dict}");
        assert_eq!(footer, want.footer, "{what}: footer");
        same_pages(&got, &want, &what);
        check_format_bytes(&got);
        open_ok(&got, &what);
    }
}

/// The builder API's argument rules: `set_dictionary` before the first entry, once, `1..=65,535` B;
/// `add_packed` refuses a stored value whose `raw_len` fails F6 or whose length is outside
/// `2..=65,535`.
#[test]
fn builder_api_rejections() {
    let mk = || Table2Builder::new(MemSink::default(), builder_options(), ID).expect("new");
    for len in [0usize, 65_536] {
        let mut b = mk();
        let r = b.set_dictionary(&vec![7u8; len]);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "dictionary of {len} B: {r:?}"
        );
    }
    let mut b = mk();
    b.add(b"a", 1, Kind::Value, b"x").expect("add");
    assert!(
        matches!(
            b.set_dictionary(&dict_bytes()),
            Err(Error::InvalidArgument(_))
        ),
        "set_dictionary after add"
    );
    let mut b = mk();
    b.set_dictionary(&dict_bytes()).expect("first");
    assert!(
        matches!(
            b.set_dictionary(&dict_bytes()),
            Err(Error::InvalidArgument(_))
        ),
        "set_dictionary twice"
    );
    // add_packed: each refused value leaves the builder able to go on.
    let mut b = mk();
    let good = pack(&repetitive(3000), None);
    let mut short = good.clone();
    short.truncate(1);
    let mut raw_small = leb(1);
    raw_small.extend_from_slice(&good[2..]);
    let mut raw_big = leb(65_537);
    raw_big.extend_from_slice(&good[2..]);
    let mut nc = vec![0x80 | (3000 & 0x7F) as u8, 0x80 | (3000 >> 7) as u8, 0x00];
    nc.extend_from_slice(&good[2..]);
    for (what, st) in [
        ("empty", Vec::new()),
        ("1 B", short),
        ("raw_len 1", raw_small),
        ("raw_len 65,537", raw_big),
        ("a non-canonical varint", nc),
        ("65,536 B", vec![0x55; 65_536]),
    ] {
        let r = b.add_packed(b"k", 5, &st);
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{what}: {r:?}");
    }
    b.add_packed(b"k", 5, &good)
        .expect("a valid packed value after the refusals");
    b.finish().expect("finish");
}

/// `set_dictionary` followed only by `add` calls (no packed value): no dictionary region and
/// `codec_mask` 0, so the footer's codec fields are `FooterCodec::default()` and the pages are the
/// build without a dictionary's, byte for byte; it opens.
#[test]
fn a_dictionary_with_no_packed_value_writes_a_codec_0_table() {
    let rows = plain_rows(&parity_rows(Some(dict_bytes())));
    let (want, want_footer) = build(&rows, None);
    let (got, footer) = build(&rows, Some(&dict_bytes()));
    assert_eq!(
        footer.codec,
        FooterCodec::default(),
        "the codec fields of a table with no packed value"
    );
    assert_eq!(
        footer, want_footer,
        "the footer of the build without a dictionary"
    );
    assert_eq!(got.len(), want.len(), "page count");
    for (p, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!(
            a == b,
            "page {p} differs from the build without a dictionary"
        );
    }
    open_ok(&got, "set_dictionary, then only add");
}

// ───────────────────────────── hostile footers ─────────────────────────────

/// A footer payload of an assembled table, edited and resealed.
#[derive(Clone)]
struct Ft {
    raw: PageBuf,
    pages: u32,
}

impl Ft {
    fn of(t: &Built) -> Ft {
        Ft {
            raw: t.footer_raw,
            pages: t.n(),
        }
    }

    fn golden() -> Ft {
        Ft::of(&golden())
    }

    fn get(&self, at: usize) -> u32 {
        le32(&self.raw, at)
    }

    fn set(&mut self, at: usize, v: u32) -> &mut Ft {
        put32(&mut self.raw, at, v);
        self
    }

    fn set64(&mut self, at: usize, v: u64) -> &mut Ft {
        put64(&mut self.raw, at, v);
        self
    }

    fn byte(&mut self, at: usize, v: u8) -> &mut Ft {
        self.raw[at] = v;
        self
    }

    /// Moves the filter, the index and the object's end by `d` pages.
    fn shift_after_region(&mut self, d: i64) -> &mut Ft {
        for at in [F_FILTER_FIRST, F_INDEX_FIRST, F_INDEX_ROOT] {
            let v = (i64::from(self.get(at)) + d) as u32;
            self.set(at, v);
        }
        self.pages = (i64::from(self.pages) + d) as u32;
        self
    }

    fn parse(&self) -> Result<Footer, Error> {
        parse(&seal_footer(&self.raw, self.pages - 1), self.pages)
    }

    /// Whether this footer is a newer build's, which is `UnsupportedVersion`; every other refusal
    /// is `Corruption`.
    fn newer(&self) -> bool {
        let b = seal_footer(&self.raw, self.pages - 1);
        fmta_util::newer_footer(&b, self.pages, ID.object_id, seed_of(&ID))
    }

    #[track_caller]
    fn accept(&self, what: &str) -> Footer {
        self.parse()
            .unwrap_or_else(|e| panic!("{what}: a valid footer is rejected: {e}"))
    }

    #[track_caller]
    fn reject(&self, what: &str) {
        match self.parse() {
            Err(e) => fmta_util::check_refusal(&e, self.newer(), what),
            Ok(_) => panic!("{what}: the hostile footer is accepted"),
        }
    }
}

/// The golden footer parses to the assembler's footer.
#[test]
fn the_golden_footer_parses() {
    let t = golden();
    assert_eq!(Ft::of(&t).accept("golden"), t.footer, "parsed footer");
}

/// F10: `codec_mask` 0 implies every new field is 0; the mask has no bit
/// but bit 4 (another bit is another version's: `UnsupportedVersion`).
#[test]
fn f10_codec_mask_0_means_no_codec_fields() {
    Ft::golden().accept("control: the golden footer");
    Ft::golden()
        .byte(F_CODEC_MASK, 0)
        .reject("mask 0 with a dictionary");
    for m in [0b10u8, 0b1_0001, 0b1_0010, 0b100, 0x80, 0xFF] {
        Ft::golden()
            .byte(F_CODEC_MASK, m)
            .reject(&format!("mask {m:#x}"));
    }
    // A codec-0 table (no packed value, no dictionary).
    let plain = assemble(&[plain_rows(&parity_rows(None))], None);
    let f = Ft::of(&plain);
    assert_eq!(
        f.accept("codec-0").codec,
        FooterCodec::default(),
        "codec-0 fields"
    );
    for (at, what) in [
        (F_DICT_FIRST, "dict_first"),
        (F_DICT_PAGES, "dict_pages"),
        (F_PACKED_RAW, "packed_raw_bytes"),
        (F_DIR, "a directory entry"),
    ] {
        f.clone().set(at, 1).reject(&format!("mask 0, {what} 1"));
    }
    f.clone()
        .byte(F_DICT_COUNT, 1)
        .reject("mask 0, dict_count 1");
}

/// F11: `dict_count` 0 exactly when `dict_pages` 0; `count` ≤ 8, `pages` ≤
/// 128; `count` ≥ 1 needs the mask.
#[test]
fn f11_count_and_pages() {
    Ft::golden().accept("control: the golden footer");
    Ft::golden()
        .byte(F_DICT_COUNT, 0)
        .reject("count 0, pages 1");
    // Pages 0 with the directory kept (the filter moved back: a tiling
    // that would otherwise hold).
    Ft::golden()
        .set(F_DICT_PAGES, 0)
        .set(F_DICT_FIRST, 0)
        .shift_after_region(-1)
        .reject("count 1, pages 0");
    Ft::golden().byte(F_DICT_COUNT, 9).reject("count 9");
    Ft::golden()
        .set(F_DICT_PAGES, 129)
        .shift_after_region(128)
        .reject("pages 129");
    // No codec page but a dictionary: mask 0 with count 1 is F10's too.
    Ft::golden().byte(F_CODEC_MASK, 0).reject("count 1, mask 0");
    // A codec table without a dictionary is valid (dict 0 on every page).
    let nd = assemble(&[parity_rows(None)], None);
    let c = Ft::of(&nd).accept("codec 4, no dictionary").codec;
    assert_eq!((c.codec_mask, c.dicts.len(), c.dict_pages), (1 << 4, 0, 0));
}

/// F12: `dict_first = group + large` and `filter_first = group + large +
/// dict_pages`, with a large region too.
#[test]
fn f12_tiling() {
    let t = golden();
    let g = t.footer.group_pages;
    Ft::of(&t).accept("control: the golden footer");
    Ft::of(&t)
        .set(F_DICT_FIRST, g + 1)
        .reject("dict_first one late");
    Ft::of(&t)
        .set(F_DICT_FIRST, g - 1)
        .reject("dict_first one early");
    Ft::of(&t)
        .shift_after_region(-1)
        .reject("the filter over the region");
    Ft::of(&t)
        .shift_after_region(1)
        .reject("a page between region and filter");
    // With 2 large pages: the region follows them. The large pages hold
    // `large_value_bytes` in `1..=8,192` (the existing footer rule, checked
    // after F12) within `raw_value_bytes - run_value_bytes`, so F12 alone
    // decides.
    let room = t.footer.raw_value_bytes - t.footer.run_value_bytes;
    let large = room.min(2 * PAGE as u64);
    assert!(large >= 1, "fixture: room for large_value_bytes");
    let mut f = Ft::of(&t);
    f.set(F_LARGE_PAGES, 2)
        .set64(F_LARGE_BYTES, large)
        .set(F_DICT_FIRST, g + 2)
        .shift_after_region(2);
    let got = f.accept("after a large region");
    assert_eq!(
        (
            got.large_first,
            got.large_pages,
            got.large_value_bytes,
            got.codec.dict_first,
            got.filter_first
        ),
        (g, 2, large, g + 2, g + 3),
        "tiling"
    );
    // F12 alone: the region at `group_pages`, over the large region.
    f.clone()
        .set(F_DICT_FIRST, g)
        .reject("the region over the large region");
    // The region does not move the large region: `large_first` stays `group_pages` (rule P4) with a
    // region and no large page; that bound alone decides.
    let mut f = Ft::of(&t);
    f.set(F_LARGE_FIRST, g + 1)
        .reject("large_first after the region");
    // A codec-4 table with no dictionary has no region (`dict_pages` 0), so `dict_first` must be 0:
    // `group_pages` there, where a region would start, is rejected too.
    let nd = assemble(&[parity_rows(None)], None);
    let ng = nd.footer.group_pages;
    Ft::of(&nd).accept("control: codec 4, no dictionary");
    Ft::of(&nd)
        .set(F_DICT_FIRST, ng)
        .reject("codec 4, no dictionary, dict_first = group_pages");
    Ft::of(&nd)
        .set(F_DICT_FIRST, 1)
        .reject("codec 4, no dictionary, dict_first 1");
    let _ = F_GROUP_PAGES;
}

/// The golden footer with a second directory entry (`len` 10, one more
/// region page), valid.
fn two_dicts() -> Ft {
    let mut f = Ft::golden();
    f.byte(F_DICT_COUNT, 2)
        .set(F_DICT_PAGES, 2)
        .set64(F_DIR + 16, 0xD1C7_0000_0000_0002)
        .set(F_DIR + 24, 1)
        .set(F_DIR + 28, 10)
        .shift_after_region(1);
    f
}

/// F13: the directory tiles the region; `len` in `1..=65,535`; distinct
/// ids; zeros after the last entry.
#[test]
fn f13_directory() {
    let f = two_dicts();
    let got = f.accept("two dictionaries");
    assert_eq!(got.codec.dicts.len(), 2);
    assert_eq!(
        got.codec.dicts[1],
        DictEntry {
            dict_id: 0xD1C7_0000_0000_0002,
            first: 1,
            len: 10
        }
    );
    f.clone().set(F_DIR + 8, 1).reject("first[0] = 1");
    f.clone()
        .set(F_DIR + 24, 2)
        .reject("first[1] past the tiling");
    f.clone().set(F_DIR + 24, 0).reject("first[1] over entry 0");
    f.clone().set(F_DIR + 28, 0).reject("len 0");
    f.clone()
        .set(F_DIR + 28, 4097)
        .reject("the last entry past dict_pages");
    f.clone().set(F_DIR + 12, 0).reject("entry 0 of len 0");
    f.clone()
        .set(F_DIR + 12, 4097)
        .reject("entry 0 of two pages in a one-page slot");
    let id0 = le64(&f.raw, F_DIR);
    f.clone().set64(F_DIR + 16, id0).reject("duplicate ids");
    // The region one page longer than the directory.
    f.clone()
        .set(F_DICT_PAGES, 3)
        .shift_after_region(1)
        .reject("the last entry ends before dict_pages");
    // Bytes after the last entry.
    for at in [
        F_DIR + 32,
        F_DIR + 40,
        F_DIR + 16 * 8 - 1,
        F_DIR + 16 * 8,
        0xFE7,
    ] {
        f.clone()
            .byte(at, 1)
            .reject(&format!("a byte at {at:#x} after the directory"));
    }
}

/// F15: the totals keep their bounds, counted over stored bytes.
#[test]
fn f15_stored_totals_keep_the_bounds() {
    let t = golden();
    Ft::of(&t).accept("control: the golden footer");
    let rv = t.footer.raw_value_bytes;
    Ft::of(&t)
        .set64(0xB0, u64::from(t.footer.group_pages) * PAGE as u64 + 1)
        .reject("run_value_bytes past the run pages");
    Ft::of(&t)
        .set64(0xA0, t.footer.run_value_bytes - 1)
        .reject("raw_value_bytes under run_value_bytes");
    assert!(
        rv < t.footer.codec.packed_raw_bytes,
        "fixture: stored total under the raw total"
    );
}

/// F16: with `codec_mask` ≠ 0, `0 < packed_raw_bytes ≤ entries × 65,536`.
#[test]
fn f16_packed_raw_bytes_bound() {
    let t = golden();
    let max = t.footer.entries * 65_536;
    Ft::of(&t).set64(F_PACKED_RAW, 0).reject("0");
    Ft::of(&t)
        .set64(F_PACKED_RAW, max + 1)
        .reject("entries × 65,536 + 1");
    Ft::of(&t).set64(F_PACKED_RAW, u64::MAX).reject("u64::MAX");
    Ft::of(&t)
        .set64(F_PACKED_RAW, max)
        .accept("entries × 65,536");
    Ft::of(&t).set64(F_PACKED_RAW, 1).accept("1");
    let _ = F_ENTRIES;
}

/// F17: an entry-free footer (range tombstones only) keeps every codec field 0.
#[test]
fn f17_entry_free_footer_zero_list() {
    use gluon_storage::range_del::FragListBuilder;
    use std::sync::Arc;
    let mut l = FragListBuilder::with_capacity(2, 3, 12);
    l.push(b"a050", Some(b"a060"), &[900, 800]).expect("push");
    l.push(b"b000", None, &[950]).expect("push");
    let mut b = Table2Builder::new(MemSink::default(), Table2Options::default(), ID).expect("new");
    b.range_dels(Arc::new(l.finish())).expect("range_dels");
    let pages = b.finish().expect("an entry-free table").0.pages;
    let n = pages.len() as u32;
    let f = parse(&pages[n as usize - 1], n).expect("the entry-free footer");
    assert_eq!(f.entries, 0);
    assert_eq!(f.codec, FooterCodec::default(), "codec fields");
    for (at, v) in [
        (F_DICT_FIRST, 1u8),
        (F_DICT_PAGES, 1),
        (F_DICT_COUNT, 1),
        (F_CODEC_MASK, 1 << 4),
        (F_PACKED_RAW, 1),
        (F_DIR, 1),
        (F_DIR + 15, 1),
    ] {
        let mut p = pages[n as usize - 1];
        p[at] = v;
        ilv_map_util::reseal(&mut p, &ID);
        match parse(&p, n) {
            Err(Error::Corruption(_)) => {}
            r => panic!("entry-free footer, byte {at:#x} = {v}: {r:?}"),
        }
    }
}

/// On an ILV table the dictionary region sits before the filter and `0xF4` stays `ilv_map_pages`:
/// the golden ILV footer with a one-page region inserted parses with both.
#[test]
fn ilv_footer_with_a_dictionary_region() {
    let t = ilv_map_util::golden();
    let g = t.footer.group_pages;
    let mut f = Ft {
        raw: t.footer_raw,
        pages: t.n_pages(),
    };
    let codec = FooterCodec {
        dict_first: g,
        dict_pages: 1,
        codec_mask: 1 << 4,
        packed_raw_bytes: 1000,
        dicts: vec![DictEntry {
            dict_id: 0xD1C7,
            first: 0,
            len: 100,
        }],
    };
    put_codec(&mut f.raw, &codec);
    f.shift_after_region(1);
    let got = f.accept("ILV + dictionary");
    assert_eq!(got.ilv_map_pages, t.footer.ilv_map_pages, "0xF4");
    assert_eq!(got.codec, codec, "codec fields");
    assert_eq!(got.filter_first, g + 1, "filter after the region");
    // The filter over the region.
    f.clone()
        .shift_after_region(-1)
        .reject("ILV: the filter over the region");
    // `0xF2..0xF4` stay zero.
    for at in [0xF2usize, 0xF3] {
        f.clone().byte(at, 1).reject(&format!("ILV: byte {at:#x}"));
    }
}

/// Every byte of the codec fields and the directory of the golden footer,
/// flipped and resealed: `parse_footer` never panics and an error is
/// `Corruption`, or `UnsupportedVersion` for an unknown mask bit.
#[test]
fn flipped_codec_bytes_never_panic() {
    let f = Ft::golden();
    let mut spots: Vec<usize> = (0xE8..0x100).collect();
    spots.extend(F_DIR..F_DIR + 16 * 9);
    for at in spots {
        for bit in [0x01u8, 0x10, 0x80] {
            let mut g = f.clone();
            g.raw[at] ^= bit;
            match g.parse() {
                Ok(_) => {}
                Err(e) => {
                    fmta_util::check_refusal(&e, g.newer(), &format!("byte {at:#x} ^ {bit:#x}"));
                }
            }
        }
    }
    let _ = (fs_with, to_pages);
}
