//! Slice IL2 (design 06 revision 7, §I.2.4 and §I.2.5): the get map's
//! record and page codec, golden map pages, golden ILV tables that open,
//! level 0's offsets column and its charge, and the runs table unchanged.
//!
//! - **Records** (§I.2.4): each shape (`0x00`, `0xFF`, `n` = 1, `n` = 254)
//!   encodes to the spec's bytes and decodes back with its length; a cut
//!   record is `Corruption`; a `Listed` record of 0 or 255 pairs is
//!   `InvalidArgument` to encode.
//! - **Golden map pages** (`tests/golden/gtb2/ilv-map-pages.txt`): a full
//!   page (4,064 B of records), a page that ends with a record that did not
//!   fit the one before, and every record shape, sealed at fixed page
//!   numbers. The test's own encoder is pinned by the file; the engine's
//!   `encode_ilv_map` must give the same pages and `decode_ilv_map` the
//!   same offsets.
//! - **Differential** (seeded): random record lists packed by the engine
//!   and the reference are equal page for page; mutated pages (resealed or
//!   not) that the reference rejects (M1-M4) the engine rejects, and what
//!   the engine accepts the reference accepts with the same offsets.
//! - **Golden tables**: `ilv-table.gtb` (4 key pages, a carried page two
//!   back, a page shared by three key pages, one map page) as whole bytes,
//!   and `ilv-table-map2.txt` (a two-page map with `0xFF` and `0x00`
//!   records) as per-page hashes. Each opens at every SIMD level with the
//!   footer it was written with, `context().ilv` set, and level 0's
//!   offsets equal to the records' positions.
//! - **Offsets** (§I.2.5) are relative to the map section's start: the
//!   same table with five filter pages in place of one has the same.
//! - **Charge** (§I.2.5, §I.4.3): an ILV twin of a builder-written runs
//!   table (same pages but `FLAG_ILV`, one filter page traded for a map
//!   page) has `resident_bytes` exactly 4 B per key page above the runs
//!   table's (the offsets column, by capacity; the map page is resident in
//!   place of the filter page), and `implied_bytes` the same 4 B more.
//! - **Runs tables** keep a zero `0xF4`, flag bit 1 clear, `ilv_map_pages`
//!   0, `context().ilv` clear and no offsets; the builder's bytes still
//!   equal slice 038's reference writer's.
//! - **Range tombstones on an ILV table** (review round 1, finding 1):
//!   §I.2.4 puts the section between the filter and the map, so its first
//!   page is `index_first − ilv_map_pages − rd_pages` (P3). The assembler
//!   writes a section there (one page, and three pages; one map page and
//!   two). Opened Full at every level, `range_dels()` is the fragments
//!   written. In a store (the table at L1 by a hand-written manifest edit,
//!   over an L2 table of keys `k0000..k0199` that its fragments cover in
//!   part): loaded Full, loaded as a shell (each shell load reads the
//!   section in one read of exactly its pages, and no load reads a map
//!   page), and promoted from a shell, each reads the table's list
//!   (`range_del_stats`) and every key of the L2 table as the fragments
//!   say.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_map_format`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_rd_util;
mod meta_util;
mod rdel_fmt_util;
mod rdel_util;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::key::Kind;
use gluon_storage::table2::{MemSink, Table2Builder, Table2Options};

use ilv_map_util::*;

/// The logical page the golden map sections start at.
const FIRST: u32 = 100;

fn concat(records: &[Vec<u8>]) -> Vec<u8> {
    records.concat()
}

fn engine_pack(records: &[Vec<u8>], first: u32, what: &str) -> Vec<PageBuf> {
    no_panic(|| encode_ilv_map(&concat(records), first, &ID))
        .unwrap_or_else(|p| panic!("{what}: encode_ilv_map panicked: {p}"))
        .unwrap_or_else(|e| panic!("{what}: encode_ilv_map: {e}"))
}

fn engine_decode(
    pages: &[PageBuf],
    first: u32,
    key_pages: u32,
    what: &str,
) -> Result<Vec<u32>, Error> {
    no_panic(|| decode_ilv_map(pages, first, &ID, key_pages))
        .unwrap_or_else(|p| panic!("{what}: decode_ilv_map panicked: {p}"))
}

// ───────────────────────────── records ─────────────────────────────

fn shapes() -> Vec<(&'static str, Rec)> {
    vec![
        ("0x00", Rec::Zero),
        ("0xFF", Rec::Unlisted),
        (
            "n=1 d=0",
            Rec::Listed {
                d: 0,
                pairs: vec![(0x5A, 0x01)],
            },
        ),
        (
            "n=1 d=16",
            Rec::Listed {
                d: 16,
                pairs: vec![(0xFF, 0x80)],
            },
        ),
        (
            "n=2 d=3",
            Rec::Listed {
                d: 3,
                pairs: vec![(0xA5, 0x81), (0x00, 0x40)],
            },
        ),
        (
            "n=254 d=1",
            Rec::Listed {
                d: 1,
                pairs: pairs(254, 0xC0),
            },
        ),
    ]
}

#[test]
fn each_record_shape_encodes_to_the_spec_bytes_and_back() {
    for (name, r) in shapes() {
        let want = r.bytes();
        let mut got = Vec::new();
        no_panic(|| r.engine().encode_into(&mut got))
            .unwrap_or_else(|p| panic!("{name}: encode_into panicked: {p}"))
            .unwrap_or_else(|e| panic!("{name}: encode_into: {e}"));
        assert_eq!(got, want, "{name}: the record's bytes");
        // Appends: a second record follows the first.
        r.engine().encode_into(&mut got).unwrap();
        assert_eq!(got.len(), 2 * want.len(), "{name}: encode_into appends");
        // Decodes with its length, also with bytes after it.
        let mut tail = want.clone();
        tail.extend_from_slice(&[0x07, 0x00, 0xEE]);
        for b in [&want, &tail] {
            let (rec, len) = no_panic(|| IlvRecord::decode(b))
                .unwrap_or_else(|p| panic!("{name}: decode panicked: {p}"))
                .unwrap_or_else(|e| panic!("{name}: decode: {e}"));
            assert_eq!(rec, r.engine(), "{name}: decoded record");
            assert_eq!(len, want.len(), "{name}: decoded length");
        }
    }
    // The largest record is 510 B (§I.2.4).
    assert_eq!(shapes()[5].1.bytes().len(), 510);
}

#[test]
fn a_listed_record_of_0_or_255_pairs_is_invalid_to_encode() {
    for n in [0usize, 255, 300] {
        let r = IlvRecord::Listed {
            d: 0,
            pairs: pairs(n.min(256), 0x01)
                .into_iter()
                .chain((256..n).map(|i| (i as u8, 0x01)))
                .collect(),
        };
        let mut out = Vec::new();
        match no_panic(|| r.encode_into(&mut out))
            .unwrap_or_else(|p| panic!("{n} pairs: encode_into panicked: {p}"))
        {
            Err(Error::InvalidArgument(_)) => {}
            other => panic!("{n} pairs: {other:?}, want InvalidArgument"),
        }
    }
}

#[test]
fn a_cut_record_is_corruption_never_a_panic() {
    let full = Rec::Listed {
        d: 2,
        pairs: pairs(254, 0x81),
    }
    .bytes();
    let mut cases: Vec<(String, Vec<u8>)> = vec![
        ("empty".into(), Vec::new()),
        ("n=1 alone".into(), vec![1]),
        ("n=1 and d".into(), vec![1, 0]),
        ("n=1, d, a tag".into(), vec![1, 0, 7]),
        ("n=3 one pair short".into(), vec![3, 0, 1, 1, 2, 1]),
    ];
    for cut in [2usize, 3, 255, 508, 509] {
        cases.push((format!("n=254 cut to {cut} B"), full[..cut].to_vec()));
    }
    for (name, b) in cases {
        match no_panic(|| IlvRecord::decode(&b))
            .unwrap_or_else(|p| panic!("{name}: decode panicked: {p}"))
        {
            Err(Error::Corruption(_)) => {}
            other => panic!("{name}: {other:?}, want Corruption"),
        }
    }
}

// ───────────────────────────── golden map pages ─────────────────────────────

/// The golden map sections: `(name, records)`.
fn map_cases() -> Vec<(&'static str, Vec<Vec<u8>>)> {
    let big = |d: u8, x: u8| {
        Rec::Listed {
            d,
            pairs: pairs(254, x),
        }
        .bytes()
    };
    // A full page: seven 510 B records and one of 494 B: 4,064 B.
    let mut full: Vec<Vec<u8>> = (0..7).map(|i| big(0, 1 + i as u8)).collect();
    full.push(
        Rec::Listed {
            d: 0,
            pairs: pairs(246, 0x03),
        }
        .bytes(),
    );
    // A page that ends at 3,570 B: the eighth 510 B record does not fit
    // (4,080 > 4,064) and opens page 1.
    let mut spill: Vec<Vec<u8>> = (0..8).map(|i| big((i % 17) as u8, 0x80 | 2)).collect();
    spill.push(Rec::Zero.bytes());
    spill.push(Rec::Unlisted.bytes());
    let shapes: Vec<Vec<u8>> = shapes().into_iter().map(|(_, r)| r.bytes()).collect();
    // The page boundary exactly: 4,064 B of 0x00 records, then one more.
    let ones: Vec<Vec<u8>> = (0..MAP_MAX + 1).map(|_| Rec::Zero.bytes()).collect();
    vec![
        ("full", full),
        ("spill", spill),
        ("shapes", shapes),
        ("zeros-4065", ones),
    ]
}

#[test]
fn golden_map_pages() {
    let mut text = String::new();
    text.push_str(
        "# gluon IL2 golden file: get-map pages (design 06 §I.2.4), sealed under the IL1\n\
         # object at logical page 100. GLUON_BLESS=1 rewrites it from the test's own\n\
         # encoder; only a commit that names the format change may change it.\n",
    );
    let mut checks = Vec::new();
    for (name, recs) in map_cases() {
        let packed = pack(&recs);
        let want = seal_map(&packed.pages, FIRST, &ID);
        let used: Vec<u32> = want.iter().map(|b| le32(b, MAP_USED)).collect();
        text.push_str(&format!(
            "case {name} records={} bytes={} pages={} used={used:?}\n",
            recs.len(),
            recs.iter().map(Vec::len).sum::<usize>(),
            want.len()
        ));
        for (i, b) in want.iter().enumerate() {
            text.push_str(&format!(
                "  page {} {:016x}\n",
                FIRST + i as u32,
                xxh3(b, 0)
            ));
        }
        checks.push((name, recs, packed, want));
    }
    // The fixed shapes, before the engine runs.
    assert_eq!(
        le32(&checks[0].3[0], MAP_USED) as usize,
        MAP_MAX,
        "fixture: full"
    );
    assert_eq!(checks[0].3.len(), 1, "fixture: full is one page");
    assert_eq!(
        (checks[1].3.len(), le32(&checks[1].3[0], MAP_USED)),
        (2, 3570),
        "fixture: spill"
    );
    assert_eq!(checks[3].3.len(), 2, "fixture: zeros-4065");
    check_golden("ilv-map-pages.txt", text.as_bytes());

    for (name, recs, packed, want) in checks {
        let got = engine_pack(&recs, FIRST, name);
        assert_eq!(got.len(), want.len(), "{name}: map pages");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            if let Some(at) = g.iter().zip(w.iter()).position(|(a, b)| a != b) {
                panic!(
                    "{name}: map page {i} differs from the reference at byte {at:#05x}: \
                     {:#04x} against {:#04x}",
                    g[at], w[at]
                );
            }
        }
        let offs = engine_decode(&want, FIRST, recs.len() as u32, name)
            .unwrap_or_else(|e| panic!("{name}: decode_ilv_map: {e}"));
        assert_eq!(offs, packed.offsets, "{name}: offsets");
        // M4 from both sides.
        for kp in [recs.len() as u32 - 1, recs.len() as u32 + 1] {
            assert!(
                matches!(
                    engine_decode(&want, FIRST, kp, name),
                    Err(Error::Corruption(_))
                ),
                "{name}: {} records accepted for {kp} key pages",
                recs.len()
            );
        }
    }
}

#[test]
fn encoding_a_cut_record_list_is_an_error_never_a_panic() {
    let mut b = Rec::Listed {
        d: 0,
        pairs: pairs(3, 1),
    }
    .bytes();
    b.pop();
    for recs in [b.clone(), vec![0x00, 0x05, 0x00]] {
        let r = no_panic(|| encode_ilv_map(&recs, FIRST, &ID))
            .unwrap_or_else(|p| panic!("encode_ilv_map panicked: {p}"));
        assert!(r.is_err(), "a cut record list was packed");
    }
}

// ───────────────────────────── differential ─────────────────────────────

/// A random record, valid in every part of M5 that does not need level 0.
fn random_record(rng: &mut SimRng) -> Rec {
    match rng.below(8) {
        0 => Rec::Zero,
        1 => Rec::Unlisted,
        _ => {
            let n = if rng.chance(1, 4) {
                254
            } else {
                1 + rng.below(254) as usize
            };
            let d = if rng.chance(1, 2) {
                0
            } else {
                1 + rng.below(16) as u8
            };
            let mut tags: Vec<u8> = (0..=255u8).collect();
            for i in (1..tags.len()).rev() {
                tags.swap(i, rng.below(i as u64 + 1) as usize);
            }
            let pairs = (0..n)
                .map(|i| {
                    let x = if d == 0 {
                        1 + rng.below(64) as u8
                    } else {
                        let low = rng.below(65) as u8;
                        if i == 0 || low == 0 || rng.chance(1, 3) {
                            0x80 | low
                        } else {
                            low
                        }
                    };
                    (tags[i], x)
                })
                .collect();
            Rec::Listed { d, pairs }
        }
    }
}

#[test]
fn map_codec_against_the_reference() {
    for seed in seeds(48) {
        let ctx = format!("seed {seed} (GLUON_ILV2_SEED={seed})");
        let mut rng = SimRng::new(0x0112_00AA ^ seed);
        let cap = if rng.chance(1, 4) { 400 } else { 40 };
        let n = 1 + rng.below(cap) as usize;
        let recs: Vec<Vec<u8>> = (0..n).map(|_| random_record(&mut rng).bytes()).collect();
        let first = rng.below(1 << 20) as u32;
        let packed = pack(&recs);
        let want = seal_map(&packed.pages, first, &ID);
        let got = engine_pack(&recs, first, &ctx);
        assert!(
            got == want,
            "{ctx}: the engine's map pages differ from the reference"
        );
        let offs = engine_decode(&want, first, n as u32, &ctx)
            .unwrap_or_else(|e| panic!("{ctx}: decode_ilv_map: {e}"));
        assert_eq!(offs, packed.offsets, "{ctx}: offsets");
        // Mutations: one byte anywhere before the checksum, resealed or not.
        for m in 0..24 {
            let mut pages = want.clone();
            let p = rng.below(pages.len() as u64) as usize;
            let at = if rng.chance(1, 2) {
                rng.below(16) as usize
            } else {
                rng.below(T_CHECKSUM as u64) as usize
            };
            let v = rng.next_u64() as u8;
            if pages[p][at] == v {
                continue;
            }
            pages[p][at] = v;
            if rng.chance(3, 4) {
                reseal(&mut pages[p], &ID);
            }
            let r = ref_decode(&pages, first, &ID, n as u32);
            let e = engine_decode(&pages, first, n as u32, &ctx);
            let what = format!("{ctx}: mutation {m}: page {p} byte {at:#05x} = {v:#04x}");
            match (&r, &e) {
                (Err(why), Ok(_)) => panic!("{what}: the engine accepted ({why})"),
                (_, Err(Error::Corruption(_))) => {}
                (_, Err(other)) => panic!("{what}: not Corruption: {other}"),
                (Ok(ro), Ok(eo)) => assert_eq!(ro, eo, "{what}: offsets"),
            }
        }
    }
}

// ───────────────────────────── golden tables ─────────────────────────────

#[test]
fn golden_ilv_table_bytes() {
    let t = golden();
    check_golden("ilv-table.gtb", t.pages.as_flattened());
}

/// Opens `t` and checks the footer, the context and every offset.
fn check_open(t: &Built, what: &str) -> Table2 {
    let tb = open_ok(&t.pages, what);
    assert_eq!(*tb.footer(), t.footer, "{what}: the parsed footer");
    assert_eq!(
        tb.footer().ilv_map_pages,
        t.map_pages,
        "{what}: ilv_map_pages"
    );
    assert!(tb.context().ilv, "{what}: context().ilv is clear");
    for i in 0..t.footer.key_pages {
        assert_eq!(
            tb.ilv_map_offset(i),
            Some(t.offsets[i as usize]),
            "{what}: key page {i}'s offset"
        );
    }
    assert_eq!(
        tb.ilv_map_offset(t.footer.key_pages),
        None,
        "{what}: an offset past the last key page"
    );
    tb
}

#[test]
fn the_golden_ilv_table_opens() {
    let t = golden();
    // The file, not only the assembler's bytes, opens.
    let path = golden_path("ilv-table.gtb");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "golden table {} is missing ({e}); GLUON_BLESS=1 writes it",
            path.display()
        )
    });
    let pages = to_pages(&bytes);
    assert!(
        pages == t.pages,
        "the golden file is not the assembler's table"
    );
    let tb = check_open(&t, "golden");
    assert_eq!(
        t.offsets,
        vec![8, 8 + 4, 8 + 5, 8 + 9],
        "fixture: records of 4, 1, 4 and 6 bytes"
    );
    // Every record shape the map can hold opens: 0xFF for any key page.
    for k in 0..4 {
        let mut s = golden_spec();
        let mut recs: Vec<Vec<u8>> = t.records.iter().map(Rec::bytes).collect();
        recs[k] = Rec::Unlisted.bytes();
        s.records = Some(recs);
        let u = assemble(&s);
        let tu = open_ok(&u.pages, &format!("K{k} 0xFF"));
        assert_eq!(
            tu.ilv_map_offset(3),
            Some(u.offsets[3]),
            "K{k} 0xFF: offsets"
        );
    }
    drop(tb);
}

#[test]
fn golden_ilv_table_with_two_map_pages() {
    let t = two_map_pages();
    let header = format!(
        "case ilv-table-map2 (C, O) = (0, 0) max_back 4 key_pages={} group_pages={} \
         map_pages={} offsets={:?}",
        t.footer.key_pages, t.footer.group_pages, t.map_pages, t.offsets
    );
    let text = hash_list(&header, &t.pages, |p| section_name(&t, p));
    check_golden("ilv-table-map2.txt", text.as_bytes());
    check_open(&t, "two map pages");
}

#[test]
fn offsets_are_relative_to_the_map_section() {
    let short = golden();
    let mut s = golden_spec();
    s.filter_blocks = Some(5 * SLOTS);
    let long = assemble(&s);
    assert_eq!(
        (
            short.footer.filter_pages_per_plane,
            long.footer.filter_pages_per_plane
        ),
        (1, 5),
        "fixture: filters"
    );
    assert_ne!(short.map_first, long.map_first, "fixture: the map moved");
    let a = check_open(&short, "one filter page");
    let b = check_open(&long, "five filter pages");
    for i in 0..4 {
        assert_eq!(
            a.ilv_map_offset(i),
            b.ilv_map_offset(i),
            "key page {i}: the offset moved with the map section"
        );
    }
    // And on two map pages: the second page's records are 4,096 + 8 + pos.
    let mut s = two_map_pages_spec();
    s.filter_blocks = Some(7 * SLOTS);
    let t = assemble(&s);
    let tb = check_open(&t, "two map pages, seven filter pages");
    assert_eq!(
        tb.ilv_map_offset(7),
        Some(4096 + 8),
        "the second page's first record"
    );
}

// ───────────────────────────── the charge ─────────────────────────────

const RUNS_ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"gluon-il2-runs-!",
    origin_shard: 12,
    object_id: 0x0000_0000_0012_0007,
    nonce: 0x1B2C_3D4E_5F60_7182,
};

/// A runs table the engine's builder writes: `n` keys of 8-byte values.
fn builder_table(n: u32) -> (Vec<PageBuf>, BTreeSet<Vec<u8>>) {
    let mut b =
        Table2Builder::new(MemSink::default(), Table2Options::default(), RUNS_ID).expect("builder");
    let mut keys = BTreeSet::new();
    for i in 0..n {
        let k = format!("il2/charge/{i:07}").into_bytes();
        b.add(
            &k,
            u64::from(i) + 1,
            Kind::Value,
            &(u64::from(i)).to_le_bytes(),
        )
        .expect("add");
        keys.insert(k);
    }
    let (sink, _) = b.finish().expect("finish");
    (sink.pages, keys)
}

fn open_runs_id(pages: &[PageBuf]) -> Table2 {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new(DIR)).unwrap();
    let path = Path::new(DIR).join("t.gtb");
    let mut f = fs.create(&path).unwrap();
    f.append(pages.as_flattened()).unwrap();
    f.sync().unwrap();
    no_panic(|| Table2::open(&fs, &path, pages.len() as u32, RUNS_ID))
        .unwrap_or_else(|p| panic!("open panicked: {p}"))
        .unwrap_or_else(|e| panic!("open: {e}"))
}

#[test]
fn level_0_offsets_cost_4_bytes_per_key_page_and_the_map_is_resident() {
    for n in [4000u32, 6000] {
        let (runs, keys) = builder_table(n);
        let twin = ilv_twin(&runs, &keys);
        let tr = open_runs_id(&runs);
        let kp = u64::from(tr.footer().key_pages);
        assert!(kp >= 5, "fixture: {kp} key pages");
        // Runs: no offsets, no ILV.
        assert!(!tr.context().ilv, "{n}: a runs table's context().ilv");
        assert_eq!(tr.ilv_map_offset(0), None, "{n}: a runs table's offset");
        let ti = open_runs_id(&twin);
        assert_eq!(ti.footer().ilv_map_pages, 1, "{n}: the twin's map pages");
        for i in 0..kp as u32 {
            assert_eq!(
                ti.ilv_map_offset(i),
                Some(8 + i),
                "{n}: key page {i}: one-byte records from offset 8"
            );
        }
        // The twin's metadata pages are as many as the runs table's (a map
        // page in place of a filter page); only the column differs.
        assert_eq!(
            ti.resident_bytes(),
            tr.resident_bytes() + 4 * kp,
            "{n} keys, {kp} key pages: resident_bytes is the runs table's plus 4 B per key page \
             (runs {}, ILV {})",
            tr.resident_bytes(),
            ti.resident_bytes()
        );
        let pages = runs.len() as u32;
        assert_eq!(
            Table2::implied_bytes(ti.footer(), pages),
            Table2::implied_bytes(tr.footer(), pages) + 4 * kp,
            "{n}: implied_bytes counts the offsets column with level 0's per-entry columns"
        );
        assert!(
            Table2::implied_bytes(ti.footer(), pages) <= ti.resident_bytes(),
            "{n}: implied above resident"
        );
    }
}

// ───────────────────────────── runs tables ─────────────────────────────

#[test]
fn a_runs_table_is_unchanged() {
    // The builder's runs footer: bit 1 clear and 0xF4 zero.
    let (runs, _) = builder_table(300);
    let f = &runs[runs.len() - 1];
    assert_eq!(le32(f, F_FLAGS), 0, "a runs footer's flags");
    assert_eq!(le32(f, F_ILV_MAP_PAGES), 0, "a runs footer's 0xF4");
    let t = open_runs_id(&runs);
    assert_eq!(t.footer().ilv_map_pages, 0);
    assert!(!t.context().ilv);
    assert_eq!(t.ilv_map_offset(0), None);
    // A checked-in golden of slice 038 opens as a runs table.
    use g3a_util::inputs::GOLDEN_ID;
    let path = golden_path("g-mixed.gtb");
    let bytes = std::fs::read(&path).expect("g-mixed.gtb");
    let pages = to_pages(&bytes);
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new(DIR)).unwrap();
    let p = Path::new(DIR).join("g.gtb");
    let mut w = fs.create(&p).unwrap();
    w.append(&bytes).unwrap();
    w.sync().unwrap();
    let g = Table2::open(&fs, &p, pages.len() as u32, GOLDEN_ID).expect("g-mixed opens");
    assert_eq!(g.footer().ilv_map_pages, 0, "g-mixed: ilv_map_pages");
    assert!(!g.context().ilv, "g-mixed: context().ilv");
    assert_eq!(g.ilv_map_offset(0), None, "g-mixed: offsets");
    // The reference writer's footer, ILV fields 0, is the builder's.
    let model = g1_util::lens_model(&[8, 100, 700, 3000, 0, 20], 7);
    let o = g3a_util::topts_co(512, 0);
    let want = g3a_util::ref_table(&model, &o, GOLDEN_ID, 1);
    let (got, _) = g3a_util::build_pages(&model, &o, GOLDEN_ID, g2_util::scalar(), "runs");
    g3a_util::assert_table_eq(&got, &want, "runs footer");
}

// ───────────────────────────── the fixtures ─────────────────────────────

/// The assembled tables' key pages pass IL1's parsers (both, every SIMD
/// level) under the context their footer gives, and every `rhash` entry
/// hashes a real page of the stream: the fixtures are valid ILV tables,
/// so a failing open is the footer or the map.
#[test]
fn the_assembled_key_pages_pass_the_il1_parsers() {
    use gluon_storage::page::{Cutoffs, TableContext};
    for (name, t) in [("golden", golden()), ("two map pages", two_map_pages())] {
        let f = &t.footer;
        let ctx = TableContext {
            object_id: ID.object_id,
            seed: seed(&ID),
            cutoffs: Cutoffs::new(usize::from(f.inline_max), usize::from(f.old_inline_max))
                .unwrap(),
            group_pages: f.group_pages,
            large_pages: f.large_pages,
            ilv: true,
            codec: gluon_storage::page::CodecContext::NONE,
        };
        for s in &t.key_specs {
            let p = s.page_no;
            ilv_page_util::accept(
                &t.pages[p as usize],
                p,
                &ctx,
                &format!("{name}: key page {p}"),
            );
            let enc = ilv_page_util::encode(s);
            for j in 0..s.covered() {
                let pg = s.covered_page(j);
                assert_eq!(
                    le64(&t.pages[p as usize], enc.offs.rhash_off + 8 * j),
                    xxh3(&t.pages[pg as usize], SEED_FILE),
                    "{name}: key page {p}: rhash[{j}] of page {pg}"
                );
            }
        }
        // Every value page is an own page of exactly one key page.
        for &v in t.value_pages.keys() {
            let owners = t
                .key_specs
                .iter()
                .filter(|s| s.page_no < v && v <= s.page_no + s.rule_run_pages() as u32)
                .count();
            assert_eq!(owners, 1, "{name}: value page {v}'s owners");
        }
    }
}

// ───────────────────── range tombstones (review round 1) ─────────────────────

/// The ILV tables with a section: the golden table and the two-map-page
/// table, each with a one-page and a three-page section.
fn rd_tables() -> Vec<(String, Built)> {
    let mut out = Vec::new();
    for (name, spec) in [
        ("golden", golden_spec()),
        ("two map pages", two_map_pages_spec()),
    ] {
        for big in [false, true] {
            let t = with_rd(spec.clone(), rd_frags(big));
            let rd = t.footer.rd.unwrap();
            out.push((
                format!(
                    "{name}, {} section page(s), {} map page(s)",
                    rd.pages, t.map_pages
                ),
                t,
            ));
        }
    }
    let pages: Vec<(u32, u32)> = out
        .iter()
        .map(|(_, t)| (t.footer.rd.unwrap().pages, t.map_pages))
        .collect();
    assert_eq!(
        pages,
        vec![(1, 1), (3, 1), (1, 2), (3, 2)],
        "fixture: (section pages, map pages)"
    );
    out
}

/// §I.2.4, P3: a Full open of an ILV table with range tombstones finds the
/// section at `index_first − ilv_map_pages − rd_pages`, before the map,
/// and reads the fragments written; the map's offsets are unchanged by it.
#[test]
fn a_full_open_of_an_ilv_table_reads_its_range_tombstones() {
    for (what, t) in rd_tables() {
        for k in levels() {
            let what = format!("{what}: level {}", k.level());
            let tb = open_at(&t.pages, k).unwrap_or_else(|e| panic!("{what}: open: {e}"));
            assert_eq!(*tb.footer(), t.footer, "{what}: the parsed footer");
            assert!(tb.context().ilv, "{what}: context().ilv is clear");
            let list = tb
                .range_dels()
                .unwrap_or_else(|| panic!("{what}: range_dels() is None"));
            assert_eq!(
                frags_of_list(list),
                t.spec.range_dels,
                "{what}: range_dels() is not the fragments written"
            );
            for i in 0..t.footer.key_pages {
                assert_eq!(
                    tb.ilv_map_offset(i),
                    Some(t.offsets[i as usize]),
                    "{what}: key page {i}'s offset"
                );
            }
        }
    }
}

/// The same table without the section opens with the same offsets: the
/// section moves the map, not the offsets (they are relative to the map).
#[test]
fn range_tombstones_move_the_map_not_its_offsets() {
    let plain = golden();
    let t = with_rd(golden_spec(), rd_frags(true));
    assert_eq!(
        t.map_first,
        plain.map_first + 3,
        "fixture: the map moved by the section"
    );
    let a = open_ok(&plain.pages, "no section");
    let b = open_ok(&t.pages, "a three-page section");
    for i in 0..4 {
        assert_eq!(
            a.ilv_map_offset(i),
            b.ilv_map_offset(i),
            "key page {i}: the offset moved with the section"
        );
    }
    assert!(a.range_dels().is_none(), "no section: no list");
}

/// Review round 1, finding 1, at the engine: an ILV table with range
/// tombstones, loaded Full, applies its fragments.
#[test]
fn a_store_reads_an_ilv_tables_range_tombstones_loaded_full() {
    let s = ilv_rd_util::build(rd_frags(false));
    let db = ilv_rd_util::open_on(Arc::new(s.sim.clone()), ilv_rd_util::opts())
        .unwrap_or_else(|e| panic!("Full: open: {e}"));
    ilv_rd_util::check_reads(&db, &s.frags, "Full");
    assert_eq!(
        ilv_rd_util::form(&db),
        Some(gluon_storage::table_cache::TableForm::Full),
        "fixture: the ILV table is Full"
    );
    ilv_rd_util::check_list(&db, &s, "Full");
    db.close().expect("close");
}

/// Review round 1, finding 1, the shell's path (`Table2::read_section`):
/// a shell reads the section in one read of exactly its pages, before the
/// map (which it does not read), and applies its fragments.
#[test]
fn a_store_reads_an_ilv_tables_range_tombstones_as_a_shell() {
    let s = ilv_rd_util::build(rd_frags(false));
    let log = meta_util::LogFs::over(Arc::new(s.sim.clone()));
    log.set_logging(true);
    let m = log.mark();
    let db = ilv_rd_util::open_on(log.arc(), ilv_rd_util::shell_opts())
        .unwrap_or_else(|e| panic!("shell: open: {e}"));
    ilv_rd_util::check_reads(&db, &s.frags, "shell");
    assert_eq!(
        ilv_rd_util::form(&db),
        Some(gluon_storage::table_cache::TableForm::Shell),
        "fixture: the ILV table is a shell"
    );
    let rd = s.t.footer.rd.unwrap();
    let sec = (
        u64::from(s.t.rd_first) * PAGE as u64,
        u64::from(rd.pages) * PAGE as u64,
    );
    let map = (
        u64::from(s.t.map_first) * PAGE as u64,
        u64::from(s.t.map_pages) * PAGE as u64,
    );
    let reads: Vec<(u64, u64)> = log
        .since(m)
        .into_iter()
        .filter(|r| r.table == ilv_rd_util::ILV_N)
        .map(|r| (r.offset, r.len))
        .collect();
    let touching = |(at, len): (u64, u64)| -> Vec<(u64, u64)> {
        reads
            .iter()
            .copied()
            .filter(|&(o, l)| o < at + len && at < o + l)
            .collect()
    };
    // A shell over a 1-byte share may be loaded again for each get (each
    // load reads the tail, then the section): every read that touches the
    // section is exactly the section, and there is one at least.
    let sec_reads = touching(sec);
    assert!(
        !sec_reads.is_empty() && sec_reads.iter().all(|&r| r == sec),
        "the shell reads the section [{}, {}) whole, in one read per load (all reads: \
         {reads:?})",
        s.t.rd_first,
        s.t.rd_first + rd.pages
    );
    assert!(
        touching(map).is_empty(),
        "the shell read the map (all reads: {reads:?})"
    );
    ilv_rd_util::check_list(&db, &s, "shell");
    db.close().expect("close");
}

/// Review round 1, finding 1, a promotion (`Table2::promoted`, the region
/// read): a Full table demoted to a shell (no I/O) and promoted again
/// reads its section and applies its fragments. (A read through the shell
/// may promote it, so the promotion comes first.)
#[test]
fn a_store_reads_an_ilv_tables_range_tombstones_after_a_promotion() {
    use gluon_storage::table_cache::TableForm;
    let s = ilv_rd_util::build(rd_frags(false));
    let full = {
        let db = ilv_rd_util::open_on(Arc::new(s.sim.clone()), ilv_rd_util::opts()).expect("open");
        db.check_table_cache().expect("load");
        let c = ilv_rd_util::charge(&db).expect("fixture: the ILV table is loaded");
        assert_eq!(
            c.form,
            TableForm::Full,
            "fixture: Full at an unlimited share"
        );
        db.close().expect("close");
        c.charge
    };
    // A share of three times the ILV table's Full charge: it loads Full
    // and unpinned (above a quarter of the share), and its promotion fits
    // beside the L2 table, Full too.
    let mut o = ilv_rd_util::opts();
    o.metadata_limit = Some(3 * full);
    o.block_cache_bytes = 0;
    let db = ilv_rd_util::open_on(Arc::new(s.sim.clone()), o).expect("open");
    db.check_table_cache().expect("load");
    let c = ilv_rd_util::charge(&db).expect("fixture: loaded");
    assert!(
        c.form == TableForm::Full && !c.pinned,
        "fixture: the ILV table is not Full and unpinned: {c:?}"
    );
    assert!(
        db.demote_table(ilv_rd_util::ILV_N).expect("demote"),
        "fixture: demote"
    );
    assert_eq!(
        ilv_rd_util::form(&db),
        Some(TableForm::Shell),
        "fixture: demoted"
    );
    assert!(
        db.promote_table(ilv_rd_util::ILV_N)
            .unwrap_or_else(|e| panic!("promote: {e}")),
        "the promotion of an ILV table with range tombstones failed"
    );
    assert_eq!(
        ilv_rd_util::form(&db),
        Some(TableForm::Full),
        "the promoted table is not Full"
    );
    ilv_rd_util::check_reads(&db, &s.frags, "promoted");
    ilv_rd_util::check_list(&db, &s, "promoted");
    db.close().expect("close");
}
