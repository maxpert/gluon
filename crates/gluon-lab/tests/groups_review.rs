//! Slice 027, review round 1: tests added after the red tests.
//!
//! - **Run cap.** A consistent group of 65 run pages, `rend` matching, that
//!   only the reader's 64-page cap rejects (finding 4).
//! - **Reader checks beyond §1.8** that had no test (finding 5), each with a
//!   page that breaks that one rule and nothing else. The pages come from a
//!   small encoder for inline-only key pages ([`encode`]), checked against
//!   the builder's bytes first.
//! - **Reader checks between pages, and large padding** (finding 6): each
//!   check the report lists as beyond the spec has a case only it rejects.
//! - **`tie_min_fill`** (finding 1): `Always` is the default and the spec's
//!   rule; the other settings follow a greedy oracle written here.
//! - **Round 2.** `AtLeast(p)` closes pages, each fill clause deciding a
//!   close on its own (M1); the model reads a run of `g + 1` pages with its
//!   key page at device gap `g` (M2).

mod groups_util;

use gluon_lab::groups::TieMinFill;
use gluon_storage::key::{key_hash, tag};
use groups_util::*;

// ───────────────────────────── helpers ─────────────────────────────

fn page_of(b: &[u8; PAGE_SIZE]) -> Page {
    let mut p = Page::zeroed();
    p.bytes_mut().copy_from_slice(b);
    p
}

/// A one-page table holding the key page `b`, with its fence entry.
fn one_page_table(b: &[u8; PAGE_SIZE], last_key: &[u8], last_seq: Seq) -> (Vec<Page>, TableMeta) {
    let meta = TableMeta {
        object_id: OBJECT_ID,
        nonce: NONCE,
        cutoffs: cut(1024, 0),
        key_pages: 1,
        group_pages: 1,
        large_pages: 0,
    };
    let _ = (last_key, last_seq);
    (vec![page_of(b)], meta)
}

fn read_one(b: &[u8; PAGE_SIZE], last_key: &[u8], last_seq: Seq) -> Result<(), Error> {
    let (pages, meta) = one_page_table(b, last_key, last_seq);
    let h = hdr(b);
    let fence = vec![GroupRef {
        page: 0,
        run: 0,
        front: h.vheap_off.div_ceil(64) as u8,
        last_key: last_key.to_vec(),
        last_seq,
    }];
    read_all(&pages, meta, &fence)
}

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
    fn of(entries: &[(&[u8], Seq, &[u8])]) -> Spec {
        Spec {
            entries: entries
                .iter()
                .map(|(k, s, v)| (k.to_vec(), *s, v.to_vec()))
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

/// Encodes an inline-only key page from `spec` at logical page 0, sealed
/// for (`OBJECT_ID`, `NONCE`), following design 04 §1.3 with the overrides.
fn encode(spec: &Spec) -> [u8; PAGE_SIZE] {
    encode_at(spec, 0)
}

/// [`encode`] at logical page `page_no`.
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
    put64(&mut b, 0xFE8, OBJECT_ID);
    put32(&mut b, 0xFF0, page_no);
    b[0xFF4] = 1;
    reseal_default(&mut b);
    b
}

/// The natural encoding equals the builder's page and reads back; then the
/// broken one must be `Corruption`.
#[track_caller]
fn expect_rule(base: &Spec, broken: &[u8; PAGE_SIZE], rule: &str) {
    let natural = encode(base);
    let t = build(&base.model(), 1024, 0, rule);
    assert_eq!(
        t.pages.len(),
        1,
        "{rule}: test bug: the base set needs one page"
    );
    if let Some(d) = diff_key_page(&natural, t.pages[0].bytes()) {
        panic!("{rule}: test bug: the encoder differs from the builder: {d}");
    }
    let (lk, ls) = base.last();
    let got = read_one(&natural, &lk, ls);
    assert!(got.is_ok(), "{rule}: control must read, got {got:?}");
    let got = read_one(broken, &lk, ls);
    assert!(
        is_corruption(&got),
        "fixed case \"{rule}\": want Corruption, got {got:?}"
    );
}

fn three(keys: [&[u8]; 3], seqs: [Seq; 3]) -> Spec {
    Spec::of(&[
        (keys[0], seqs[0], b"value-0"),
        (keys[1], seqs[1], b"value-1"),
        (keys[2], seqs[2], b"value-2"),
    ])
}

// ───────────────────────────── finding 5: reader checks ─────────────────────────────

#[test]
fn check_ilevel_must_be_zero() {
    let base = three([b"alpha", b"bravo", b"charlie"], [10, 12, 14]);
    let mut b = encode(&base);
    b[0x09] = 1;
    reseal_default(&mut b);
    expect_rule(&base, &b, "ilevel 1 on a key page");
}

#[test]
fn check_aux_must_be_zero() {
    let base = three([b"alpha", b"bravo", b"charlie"], [10, 12, 14]);
    let mut b = encode(&base);
    put32(&mut b, 0x28, 7);
    reseal_default(&mut b);
    expect_rule(&base, &b, "aux 7 on a key page");
}

#[test]
fn check_seq_w_is_the_minimal_width() {
    // Span 4 fits one byte; a consistent page with 2-byte deltas.
    let base = three([b"alpha", b"bravo", b"charlie"], [10, 12, 14]);
    let mut s = base.clone();
    s.seq_w = Some(2);
    expect_rule(&base, &encode(&s), "seq_w 2 where 1 holds the span");
    let mut s = base.clone();
    s.seq_w = Some(8);
    expect_rule(&base, &encode(&s), "seq_w 8 where 1 holds the span");
}

#[test]
fn check_head_bytes_past_valid_count_are_zero() {
    // "k1", "k2", "k3": cp_len 1, one valid head byte each.
    let base = three([b"k1", b"k2", b"k3"], [10, 12, 14]);
    let mut b = encode(&base);
    let stored = ((u32::from_be_bytes([b'1', 0x01, 0, 0]) ^ 0x8000_0000) as i32).to_le_bytes();
    b[0x80..0x84].copy_from_slice(&stored);
    reseal_default(&mut b);
    expect_rule(&base, &b, "head byte 1 non-zero with 1 valid head byte");
}

#[test]
fn check_short_head_has_no_suffix() {
    // Entry 1 claims 3 valid head bytes but keeps its 3-byte suffix: the
    // key it spells, "k222222", is in order and its tag is made to match.
    let base = three([b"k1111111", b"k2222222", b"k3333333"], [10, 12, 14]);
    let mut b = encode(&base);
    let go = 0x80;
    let stored = ((u32::from_be_bytes([b'2', b'2', b'2', 0]) ^ 0x8000_0000) as i32).to_le_bytes();
    b[go + 4..go + 8].copy_from_slice(&stored);
    b[go + 0x70 + 1] = 1 << 3;
    b[go + 0x40 + 1] = tag(key_hash(b"k222222"));
    reseal_default(&mut b);
    expect_rule(&base, &b, "3 valid head bytes and a suffix");
}

#[test]
fn check_tag_matches_the_key() {
    let base = three([b"alpha", b"bravo", b"charlie"], [10, 12, 14]);
    let mut b = encode(&base);
    b[0x80 + 0x40 + 1] ^= 0x01;
    reseal_default(&mut b);
    expect_rule(&base, &b, "tag of entry 1 off by one bit");
}

#[test]
fn check_key_heap_fully_claimed() {
    let base = three([b"alpha-key", b"bravo-key", b"charlie-key"], [10, 12, 14]);
    let mut s = base.clone();
    s.kheap_extra = 1;
    expect_rule(&base, &encode(&s), "one unclaimed key-heap byte");
}

#[test]
fn check_value_heap_fully_claimed() {
    let base = three([b"alpha", b"bravo", b"charlie"], [10, 12, 14]);
    let mut s = base.clone();
    s.vheap_extra = 1;
    expect_rule(&base, &encode(&s), "one unclaimed value-heap byte");
}

#[test]
fn check_seq_base_and_max_are_entry_seqs() {
    let base = three([b"alpha", b"bravo", b"charlie"], [10, 12, 14]);
    let mut s = base.clone();
    s.seq_base = Some(9);
    expect_rule(&base, &encode(&s), "seq_base below every seq");
    let mut s = base.clone();
    s.seq_max = Some(15);
    expect_rule(&base, &encode(&s), "seq_max above every seq");
}

#[test]
fn check_cp_len_is_exact() {
    // "pa1".."pa3" share "pa"; a consistent page that claims only "p".
    let base = three([b"pa1", b"pa2", b"pa3"], [10, 12, 14]);
    let mut s = base.clone();
    s.cp = Some(1);
    expect_rule(&base, &encode(&s), "cp_len 1 where the keys share 2");
    let mut s = base.clone();
    s.cp = Some(0);
    expect_rule(&base, &encode(&s), "cp_len 0 where the keys share 2");
}

// ───────────────────────────── finding 4: the run cap ─────────────────────────────

/// Two groups: key page 0 with `lens` as run values under `C` = 1,024 (keys
/// "a", "b", ...), then key page "z" with one inline value.
fn two_groups(lens: &[usize]) -> (Vec<Page>, TableMeta, Vec<GroupRef>) {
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
    let meta = TableMeta {
        object_id: OBJECT_ID,
        nonce: NONCE,
        cutoffs: cut(1024, 0),
        key_pages: 2,
        group_pages: pages.len() as u32,
        large_pages: 0,
    };
    let last = es.last().unwrap();
    let fence = vec![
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
    (pages, meta, fence)
}

#[test]
fn a_consistent_group_of_65_run_pages_is_rejected_by_the_cap_only() {
    // Control: 4 values of 65,536 bytes, a run of exactly 64 pages.
    let (pages, meta, fence) = two_groups(&[65_536; 4]);
    assert_eq!(meta.group_pages, 66, "control: group_pages");
    let got = read_all(&pages, meta, &fence);
    assert!(got.is_ok(), "control: a 64-page run must read, got {got:?}");

    // One more 2,000-byte value: 65 run pages, rend[n-1] = 264,144, every
    // step in 1..=65,536, rhash and padding right, the footer rule
    // group_pages <= 65 x key_pages holding (67 <= 130).
    let (pages, meta, fence) = two_groups(&[65_536, 65_536, 65_536, 65_536, 2000]);
    let h = hdr(pages[0].bytes());
    assert_eq!(h.run_pages, 65, "test bug: run_pages");
    assert_eq!(meta.group_pages, 67, "test bug: group_pages");
    let got = read_all(&pages, meta, &fence);
    assert!(
        is_corruption(&got),
        "fixed case \"a 65-page run\": want Corruption, got {got:?}"
    );
}

// ───────────────────────────── finding 1: tie_min_fill ─────────────────────────────

/// Shape 3 keys with `per` ids per entity.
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

/// The greedy partition of §1.4 with the tie rule gated by `t`: entry
/// counts per key page.
fn oracle_partition(m: &Model, c: usize, o: usize, t: TieMinFill) -> Vec<usize> {
    let es = oracle_entries(m, c, o);
    let mut out = Vec::new();
    let mut start = 0usize;
    for i in 1..es.len() {
        let open = &es[start..i];
        let mut with = open.to_vec();
        with.push(es[i].clone());
        let l = layout(&with);
        let mut close = l.end > PAYLOAD_END || with.len() > 256 || l.run_len > MAX_RUN_BYTES;
        let old_cp = common_prefix(&open[0].key, &open[open.len() - 1].key);
        let new_cp = common_prefix(&open[0].key, &es[i].key).min(old_cp);
        if open.len() >= 16 && old_cp - new_cp > 4 {
            let lo = layout(open);
            close |= match t {
                TieMinFill::Always => true,
                TieMinFill::Off => false,
                TieMinFill::AtLeast(p) => {
                    let p = usize::from(p);
                    100 * lo.end >= p * PAYLOAD_END
                        || 100 * lo.run_len >= p * MAX_RUN_BYTES
                        || 100 * open.len() >= p * 256
                }
            };
        }
        if close {
            out.push(i - start);
            start = i;
        }
    }
    out.push(es.len() - start);
    out
}

fn build_tie(m: &Model, c: usize, o: usize, t: TieMinFill) -> GroupTable {
    let mut b = GroupBuilder::new(cut(c, o), OBJECT_ID, NONCE).with_tie_min_fill(t);
    for e in m.entries() {
        b.add(&e.key, e.seq, e.kind, &e.value).expect("add");
    }
    b.finish().expect("finish")
}

#[test]
fn tie_min_fill_always_is_the_default_builder() {
    for per in [16u64, 47] {
        let m = entity_model(per, 12, 1536);
        let a = build(&m, 1024, 0, "default");
        let b = build_tie(&m, 1024, 0, TieMinFill::Always);
        assert_eq!(a.pages.len(), b.pages.len(), "per {per}: page count");
        for (p, (x, y)) in a.pages.iter().zip(&b.pages).enumerate() {
            assert!(x.bytes() == y.bytes(), "per {per}: page {p} differs");
        }
    }
}

#[test]
fn tie_min_fill_partitions_match_the_greedy_oracle_and_read_back() {
    let settings = [
        TieMinFill::Always,
        TieMinFill::AtLeast(50),
        TieMinFill::AtLeast(75),
        TieMinFill::Off,
    ];
    for (per, len, c) in [
        (16u64, 1536usize, 1024usize),
        (47, 1536, 1024),
        (24, 4500, 1024),
        (16, 100, 0),
        (20, 30, 1024),
    ] {
        let m = entity_model(per, 14, len);
        let mut sizes = Vec::new();
        for t in settings {
            let ctx = format!("per {per} len {len} C={c} {t:?}");
            let tb = build_tie(&m, c, 0, t);
            let got: Vec<usize> = key_page_numbers(&tb)
                .iter()
                .map(|&p| hdr(tb.pages[p as usize].bytes()).n)
                .collect();
            assert_eq!(got, oracle_partition(&m, c, 0, t), "{ctx}: partition");
            let r = Reader::open(&tb.pages, tb.meta).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let all = r.scan().unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
            assert_eq!(all.len(), m.len(), "{ctx}: entries");
            for (g, e) in all.iter().zip(m.entries()) {
                assert!(g.key == e.key && g.value == e.value, "{ctx}: entry");
            }
            sizes.push(got.len());
        }
        // Weaker gating never makes more key pages.
        assert!(
            sizes.windows(2).all(|w| w[0] >= w[1]),
            "per {per} len {len}: key pages by setting {sizes:?}"
        );
    }
    // The tie fires under Always at 16 ids per entity and not with Off.
    let m = entity_model(16, 14, 1536);
    let a = key_page_numbers(&build_tie(&m, 1024, 0, TieMinFill::Always)).len();
    let off = key_page_numbers(&build_tie(&m, 1024, 0, TieMinFill::Off)).len();
    assert!(a > off, "16 per entity: Always {a} key pages, Off {off}");
}

// ───────────────────────────── finding 6: checks across pages ─────────────────────────────

fn meta_of(key_pages: u32, group_pages: u32, large_pages: u32, c: usize, o: usize) -> TableMeta {
    TableMeta {
        object_id: OBJECT_ID,
        nonce: NONCE,
        cutoffs: cut(c, o),
        key_pages,
        group_pages,
        large_pages,
    }
}

fn ref_of(b: &[u8; PAGE_SIZE], page: u32, spec: &Spec) -> GroupRef {
    let (last_key, last_seq) = spec.last();
    GroupRef {
        page,
        run: 0,
        front: hdr(b).vheap_off.div_ceil(64) as u8,
        last_key,
        last_seq,
    }
}

/// Two inline key pages: `first` at page 0 and `second` at page 1.
fn two_pages(first: &Spec, second: &Spec) -> (Vec<Page>, TableMeta, Vec<GroupRef>) {
    let (b0, b1) = (encode_at(first, 0), encode_at(second, 1));
    let fence = vec![ref_of(&b0, 0, first), ref_of(&b1, 1, second)];
    (
        vec![page_of(&b0), page_of(&b1)],
        meta_of(2, 2, 0, 1024, 0),
        fence,
    )
}

#[test]
fn check_entries_stay_in_order_across_key_pages() {
    let first = three([b"bravo", b"charlie", b"delta"], [10, 12, 14]);
    let control = three([b"echo", b"foxtrot", b"golf"], [20, 21, 22]);
    let (pages, meta, fence) = two_pages(&first, &control);
    let got = read_all(&pages, meta, &fence);
    assert!(
        got.is_ok(),
        "control: two pages in order must read, got {got:?}"
    );
    // Each page is valid alone; page 1 starts below page 0's last key.
    let behind = three([b"charlie2", b"foxtrot", b"golf"], [20, 21, 22]);
    let (pages, meta, fence) = two_pages(&first, &behind);
    let got = read_all(&pages, meta, &fence);
    assert!(
        is_corruption(&got),
        "fixed case \"page 1 starts before page 0 ends\": want Corruption, got {got:?}"
    );
}

#[test]
fn check_cont_next_agrees_with_the_next_cont_prev() {
    let first = three([b"bravo", b"charlie", b"delta"], [10, 12, 14]);
    let second = three([b"echo", b"foxtrot", b"golf"], [20, 21, 22]);
    let mut b0 = encode_at(&first, 0);
    let b1 = encode_at(&second, 1);
    let flags = hdr(&b0).flags;
    put16(&mut b0, 0x02, flags | CONT_NEXT);
    reseal_default(&mut b0);
    let pages = vec![page_of(&b0), page_of(&b1)];
    let got = Reader::open(&pages, meta_of(2, 2, 0, 1024, 0));
    assert!(
        is_corruption(&got),
        "fixed case \"CONT_NEXT, next page without CONT_PREV\": want Corruption, got {:?}",
        got.map(|_| ())
    );
}

#[test]
fn check_group_at_matches_the_refs_last_key_and_seq() {
    let first = three([b"bravo", b"charlie", b"delta"], [10, 12, 14]);
    let second = three([b"echo", b"foxtrot", b"golf"], [20, 21, 22]);
    let (pages, meta, fence) = two_pages(&first, &second);
    let r = Reader::open(&pages, meta).expect("control: open");
    for g in &fence {
        assert!(r.group_at(g).is_ok(), "control: group_at {}", g.page);
    }
    let mut bad = fence[0].clone();
    bad.last_seq += 1;
    let got = r.group_at(&bad).map(|_| ());
    assert!(
        is_corruption(&got),
        "fixed case \"ref last_seq + 1\": got {got:?}"
    );
    let mut bad = fence[1].clone();
    bad.last_key = b"golfz".to_vec();
    let got = r.group_at(&bad).map(|_| ());
    assert!(
        is_corruption(&got),
        "fixed case \"ref last_key changed\": got {got:?}"
    );
}

#[test]
fn check_get_requires_the_next_fence_entry_after_cont_next() {
    // One key with 120 versions of 100 bytes inline: several key pages
    // joined by CONT_NEXT.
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
    assert!(
        t.meta.key_pages >= 3,
        "test bug: {} key pages",
        t.meta.key_pages
    );
    let r = Reader::open(&t.pages, t.meta).expect("control: open");
    let got = r.get(&t.fence, b"hot-key", 1000).map(|g| g.map(|e| e.seq));
    assert!(
        matches!(got, Ok(Some(1000))),
        "control: oldest version, got {got:?}"
    );
    // The fence without its second entry: the walk from page 0 finds the
    // third key page where the next one must be.
    let mut fence = t.fence.clone();
    fence.remove(1);
    let got = r.get(&fence, b"hot-key", 1000).map(|g| g.map(|e| e.seq));
    assert!(
        is_corruption(&got),
        "fixed case \"fence entry after CONT_NEXT missing\": want Corruption, got {got:?}"
    );
}

#[test]
fn check_large_segment_padding_is_zero_even_with_matching_hashes() {
    // One 70,000-byte value: a directory page, then segment 0 (16 pages)
    // and segment 1 (4,464 bytes in 2 pages, 3,728 bytes of padding).
    let mut rng = SimRng::new(70);
    let mut m = Model::default();
    m.put(b"big", 9, Kind::Value, &value_bytes(&mut rng, 70_000));
    let t = build(&m, 1024, 0, "one large value");
    assert_eq!(t.meta.large_pages, 19, "test bug: large pages");
    let got = read_all(&t.pages, t.meta, &t.fence);
    assert!(got.is_ok(), "control: must read, got {got:?}");

    let mut pages = t.pages.clone();
    let dir = t.meta.group_pages as usize;
    let last = dir + 18;
    pages[last].bytes_mut()[4095] = 0x5A;
    // Segment 1's hash, the directory entry, and the reference's check.
    let mut padded = Vec::new();
    for page in &pages[dir + 17..=dir + 18] {
        padded.extend_from_slice(page.bytes());
    }
    let seg = xxh3(&padded, SEED_FILE);
    put64(pages[dir].bytes_mut(), 8, seg);
    let entries = pages[dir].bytes()[..16].to_vec();
    let check = xxh3(&entries, SEED_FILE);
    reseal_default(pages[dir].bytes_mut());
    let kp = pages[0].bytes_mut();
    let h = hdr(kp);
    put64(kp, h.vheap_off + 8, check);
    reseal_default(kp);
    let got = read_all(&pages, t.meta, &t.fence);
    assert!(
        is_corruption(&got),
        "fixed case \"segment padding byte set, hashes recomputed\": want Corruption, got {got:?}"
    );
}

// ───────────────────────────── round 2, M1: the gated tie rule closes pages ─────────────────────────────

/// Which of `AtLeast(p)`'s fill clauses held, `[payload, run, n]`, at each
/// close that the gated tie rule alone made (no hard rule would have closed).
fn gated_closes(m: &Model, c: usize, o: usize, p: u8) -> Vec<[bool; 3]> {
    let es = oracle_entries(m, c, o);
    let p = usize::from(p);
    let mut out = Vec::new();
    let mut start = 0usize;
    for i in 1..es.len() {
        let open = &es[start..i];
        let mut with = open.to_vec();
        with.push(es[i].clone());
        let l = layout(&with);
        let hard = l.end > PAYLOAD_END || with.len() > 256 || l.run_len > MAX_RUN_BYTES;
        let old_cp = common_prefix(&open[0].key, &open[open.len() - 1].key);
        let new_cp = common_prefix(&open[0].key, &es[i].key).min(old_cp);
        let mut close = hard;
        if !hard && open.len() >= 16 && old_cp - new_cp > 4 {
            let lo = layout(open);
            let clauses = [
                100 * lo.end >= p * PAYLOAD_END,
                100 * lo.run_len >= p * MAX_RUN_BYTES,
                100 * open.len() >= p * 256,
            ];
            if clauses.iter().any(|&x| x) {
                out.push(clauses);
                close = true;
            }
        }
        if close {
            start = i;
        }
    }
    out
}

/// Builds `m` under `AtLeast(p)`; checks the partition against the oracle,
/// that it differs from `Off` and from `Always`, that the table reads back,
/// and that some gated close was made by clause `only` alone (0 payload,
/// 1 run, 2 n).
#[track_caller]
fn expect_gated_close(m: &Model, c: usize, p: u8, only: usize, ctx: &str) {
    let closes = gated_closes(m, c, 0, p);
    let mut want = [false; 3];
    want[only] = true;
    assert!(
        closes.contains(&want),
        "{ctx}: test bug: no close by clause {only} alone; closes {closes:?}"
    );
    let t = TieMinFill::AtLeast(p);
    let tb = build_tie(m, c, 0, t);
    let got: Vec<usize> = key_page_numbers(&tb)
        .iter()
        .map(|&q| hdr(tb.pages[q as usize].bytes()).n)
        .collect();
    assert_eq!(got, oracle_partition(m, c, 0, t), "{ctx}: partition");
    let off: Vec<usize> = {
        let tb = build_tie(m, c, 0, TieMinFill::Off);
        key_page_numbers(&tb)
            .iter()
            .map(|&q| hdr(tb.pages[q as usize].bytes()).n)
            .collect()
    };
    assert_ne!(
        got, off,
        "{ctx}: the gated rule must close a page Off does not"
    );
    let r = Reader::open(&tb.pages, tb.meta).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    let all = r.scan().unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    assert_eq!(all.len(), m.len(), "{ctx}: entries");
}

#[test]
fn tie_min_fill_run_clause_closes_at_75() {
    // 4,500 B run values: 44 entries fill 75% of the run cap, while the
    // payload and n stay far below 75%.
    let m = entity_model(150, 6, 4500);
    expect_gated_close(&m, 1024, 75, 1, "150/entity 4,500 B C=1,024 AtLeast(75)");
}

#[test]
fn tie_min_fill_payload_clause_closes_at_50() {
    // 30 B inline values: the payload passes 50% long before n reaches 128.
    let m = entity_model(200, 6, 30);
    expect_gated_close(&m, 1024, 50, 0, "200/entity 30 B C=1,024 AtLeast(50)");
}

#[test]
fn tie_min_fill_n_clause_closes_at_50() {
    // Empty values and keys sharing all but their last bytes: a few payload
    // bytes per entry, so a page of one 140-key entity is 55% full by n
    // with its payload under 50% (the helper checks that only n decided).
    let m = entity_model(140, 6, 0);
    expect_gated_close(&m, 1024, 50, 2, "140/entity 0 B C=1,024 AtLeast(50)");
}

#[test]
fn tie_min_fill_run_clause_closes_at_50_with_key_only_pages() {
    // C = 0, 4,500 B: a 40-key entity fills 69% of the run cap, with n at
    // 16% and a key page that holds keys only.
    let m = entity_model(40, 6, 4500);
    expect_gated_close(&m, 0, 50, 1, "40/entity 4,500 B C=0 AtLeast(50)");
}

// ───────────────────────────── round 2, M2: the device gap ─────────────────────────────

/// Design 03 §4.5's gap `g` counts the pages strictly between two reads, so
/// a cold key page and a run of `g + 1` pages are one read; a run of
/// `g + 2` pages is not. `CacheConfig::for_device_gap` maps `g` onto the
/// model's whole-group limit.
#[test]
fn model_gap_reads_a_run_of_g_plus_one_whole() {
    for g in [0u32, 1, 4] {
        for run in [g + 1, g + 2] {
            // Four keys whose run values fill exactly `run` pages.
            let total = run as usize * PAGE_SIZE;
            let mut rng = SimRng::new(0x5EED + u64::from(run));
            let mut m = Model::default();
            for i in 0..4u64 {
                let len = total / 4 - usize::from(i == 3) * 8;
                m.put(
                    format!("k{i}").as_bytes(),
                    1 + i,
                    Kind::Value,
                    &value_bytes(&mut rng, len),
                );
            }
            let ctx = format!("g = {g}, run = {run}");
            let t = build(&m, 0, 0, &ctx);
            assert_eq!(
                hdr(t.pages[0].bytes()).run_pages,
                run as usize,
                "{ctx}: run_pages"
            );
            let cfg = CacheConfig::for_device_gap(64, 64, g);
            let mut model = ColdReadModel::new(&t, cfg).expect("model");
            let got = model.get(b"k3").expect("get");
            let want = if run <= g + 1 {
                GetCost {
                    found: true,
                    reads: 1,
                    pages: 1 + run,
                }
            } else {
                // Key page, then the last value's pages.
                let start = 3 * (total / 4);
                let end = start + total / 4 - 8;
                let span = end.div_ceil(PAGE_SIZE) - start / PAGE_SIZE;
                GetCost {
                    found: true,
                    reads: 2,
                    pages: 1 + span as u32,
                }
            };
            assert_eq!(got, want, "{ctx}: cold get of the last value");
        }
    }
}
