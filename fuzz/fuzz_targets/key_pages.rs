//! Key pages (design 04 §1.3, design 06 §I.2.3 and §3.1), runs and interleaved: a resealed
//! hostile page through both parsers, then every public accessor a get or a scan uses.
//!
//! Input: `[flags, page_no, page bytes 0..0xFF8..]` (missing bytes are zero). The reseal always
//! rewrites the trailer's object id, page number, page type and checksum. With [`FIX_KEYS`] it
//! also rewrites what is derived from the keys (tags, hints, `prefix16`): the one-byte tag of
//! each key would otherwise hide most changed keys from the rules after it.
//!
//! Checks: no panic and nothing AddressSanitizer reports; every rejection is `Corruption`;
//! `parse_key_page` and the view at every level agree on the verdict and on every answer, and
//! the searches agree with a naive scan of the entries.
#![no_main]

use std::sync::LazyLock;

use gluon_fuzz::{SimRng, le16, tally, text, write_seeds};
use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::Error;
use gluon_storage::compress::{Packed, ValueEncoder};
use gluon_storage::key::{Kind, MAX_SEQ, key_hash, tag};
use gluon_storage::page::testing::{Step, test_check, test_check_until};
use gluon_storage::page::{
    BuilderConfig, CodecContext, Cutoffs, GroupBuilder, KeyPage, KeyPageView, ObjectIdentity,
    PAGE_SIZE, PageBuf, PageEntry, TableContext, ValueKind, ValueLayout, ValueLoc, parse_key_page,
    validate_key_page,
};
use libfuzzer_sys::fuzz_target;

const FIX_KEYS: u8 = 1 << 0;
/// The table's `ILV_TABLE`.
const ILV: u8 = 1 << 1;
/// Bits 2-3: the table's `(C, O)`.
const CUTOFFS: [(usize, usize); 4] = [(512, 0), (0, 0), (2048, 2048), (64, 32)];
/// The footer has `codec_mask` bit 1 and one dictionary.
const CODEC: u8 = 1 << 4;
/// `group_pages` ends right after this page's own run-less group.
const LAST_GROUP: u8 = 1 << 5;

const DICT_ID: u64 = 0x1122_3344_5566_7788;
const ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"gluon-fuzz-uuid!",
    origin_shard: 3,
    object_id: 42,
    nonce: 9,
};

static SEED: LazyLock<u64> = LazyLock::new(|| ID.seed());
static KERNELS: LazyLock<Vec<&'static Kernels>> = LazyLock::new(|| {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).unwrap())
        .collect()
});

fn context(flags: u8, page_no: u32) -> TableContext {
    let (c, o) = CUTOFFS[usize::from(flags >> 2 & 3)];
    let mut codec = CodecContext::NONE;
    if flags & CODEC != 0 {
        codec.codec_mask = 0b10;
        codec.dict_count = 1;
        codec.dict_ids[0] = DICT_ID;
    }
    TableContext {
        object_id: ID.object_id,
        seed: *SEED,
        cutoffs: Cutoffs::new(c, o).unwrap(),
        group_pages: if flags & LAST_GROUP != 0 {
            page_no + 1
        } else {
            1000
        },
        large_pages: 100,
        ilv: flags & ILV != 0,
        codec,
    }
}

/// Entry `i`'s stored head and kinds byte.
fn lane(b: &PageBuf, i: usize) -> ([u8; 4], u8, usize) {
    let go = 0x80 + 128 * (i / 16);
    let at = go + 4 * (i % 16);
    (
        [b[at], b[at + 1], b[at + 2], b[at + 3]],
        b[go + 0x70 + i % 16],
        go,
    )
}

/// Rewrites every tag, the hints and `prefix16` from the keys as the columns give them, as far
/// as they can be read.
fn fix_keys(b: &mut PageBuf) -> Option<()> {
    let n = le16(b, 0x04)?.clamp(1, 256);
    let kheap = le16(b, 0x0E)?;
    let cp = le16(b, 0x06)?;
    let n = n.min((PAGE_SIZE - 0x80) / 128 * 16);
    let p16 = cp.min(16);
    let prefix = b.get(kheap..kheap + cp)?.to_vec();
    b[0x30..0x40].fill(0);
    b[0x30..0x30 + p16].copy_from_slice(&prefix[..p16]);
    let mut start = cp;
    for i in 0..n {
        let (stored, kinds, go) = lane(b, i);
        let end = le16(b, go + 0x50 + 2 * (i % 16))?;
        let valid = 4usize.saturating_sub(usize::from(kinds >> 3 & 7));
        let head = (u32::from_le_bytes(stored) ^ 0x8000_0000).to_be_bytes();
        let mut key = prefix.clone();
        key.extend_from_slice(&head[..valid]);
        key.extend_from_slice(b.get(kheap + start..kheap + end)?);
        b[go + 0x40 + i % 16] = tag(key_hash(&key));
        if i % 16 == 15 || i == n - 1 {
            b[0x40 + 4 * (i / 16)..][..4].copy_from_slice(&stored);
        }
        start = end;
    }
    Some(())
}

/// Feature `plant`: a copy of the key pass that trusts `kend`, on a page whose checksum, header
/// and sections passed the engine's own checks: the bug of a parser that leaves out K4.
fn planted_key_pass(b: &PageBuf, page_no: u32, ctx: &TableContext) {
    if test_check_until(Step::Header, b, page_no, ctx, None, KERNELS[0], None).is_err() {
        return;
    }
    let (n, cp) = (le16(b, 0x04).unwrap(), le16(b, 0x06).unwrap());
    let (off, len) = (le16(b, 0x0E).unwrap(), le16(b, 0x10).unwrap());
    let kheap = &b[off..off + len];
    let mut start = cp;
    for i in 0..n {
        let end = le16(b, lane(b, i).2 + 0x50 + 2 * (i % 16)).unwrap();
        std::hint::black_box(&kheap[start..end]);
        start = end;
    }
}

/// The input's page and its context.
fn page_of(data: &[u8]) -> Option<(PageBuf, u32, TableContext)> {
    let [flags, page_no, body @ ..] = data else {
        return None;
    };
    let mut b = [0u8; PAGE_SIZE];
    let len = body.len().min(0xFF8);
    b[..len].copy_from_slice(&body[..len]);
    if flags & FIX_KEYS != 0 {
        fix_keys(&mut b);
    }
    b[0xFE8..0xFF0].copy_from_slice(&ID.object_id.to_le_bytes());
    b[0xFF0..0xFF4].copy_from_slice(&u32::from(*page_no).to_le_bytes());
    b[0xFF4] = 1;
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&b[..0xFF8], *SEED);
    b[0xFF8..].copy_from_slice(&sum.to_le_bytes());
    Some((b, u32::from(*page_no), context(*flags, u32::from(*page_no))))
}

fn seeds() -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(2);
    let mut enc = ValueEncoder::with_level(SimdLevel::Scalar).unwrap();
    let mut out = Vec::new();
    for ilv in [false, true] {
        for (c, &(inline_max, old_inline_max)) in CUTOFFS.iter().enumerate() {
            for shape in 0..4u32 {
                let config = BuilderConfig {
                    inline_max,
                    old_inline_max,
                    lean_pages: shape == 1,
                    value_layout: if ilv {
                        ValueLayout::Interleaved { max_back: 4 }
                    } else {
                        ValueLayout::Runs
                    },
                    ..BuilderConfig::default()
                };
                let mut g = GroupBuilder::new(config, ID).unwrap();
                let packed = shape == 2;
                if packed {
                    g.set_dict(1, DICT_ID).unwrap();
                }
                let versions = if shape == 3 { 3 } else { 1 };
                for i in 0u8..[3, 40, 12, 9][shape as usize] {
                    let key = match shape {
                        0 => format!("k{i}").into_bytes(),
                        1 => format!("user{:012}", u32::from(i) * 7).into_bytes(),
                        2 => [&[0xFF; 20][..], &[i, 0, 0xFF, i][..i as usize % 5]].concat(),
                        _ => format!("tenant/{i}/{}", "x".repeat(usize::from(i))).into_bytes(),
                    };
                    // The keys of shape 2 must rise: a distinct byte after the prefix.
                    let key = if packed {
                        [&key[..20], &[i], &key[20..]].concat()
                    } else {
                        key
                    };
                    for v in 0..versions {
                        let seq = 1000 * u64::from(shape * shape) + 100 - v;
                        if i % 7 == 5 {
                            g.add(&key, seq, Kind::Tombstone, &[]).unwrap();
                            continue;
                        }
                        let max = if shape == 1 { 30 } else { 1500 };
                        let len = 9 + rng.below(max) as usize;
                        let mut value = text(&mut rng, len);
                        if shape == 0 && i == 1 {
                            value.resize(70_000, 7);
                        }
                        let mut stored = Vec::new();
                        if packed && let Packed::Stored(_) = enc.pack(&value, None, 0, &mut stored)
                        {
                            g.add_packed(&key, seq, &stored).unwrap();
                        } else {
                            g.add(&key, seq, Kind::Value, &value).unwrap();
                        }
                    }
                }
                let r = g.finish().unwrap();
                for page in r.refs.iter().take(2).map(|r| r.page) {
                    let mut flags = (c as u8) << 2;
                    flags |= if ilv { ILV } else { 0 } | if packed { CODEC } else { 0 };
                    let bytes = &r.pages[page as usize][..0xFF8];
                    for flags in [flags, flags | FIX_KEYS] {
                        let s = [&[flags, page as u8], bytes].concat();
                        let (b, no, ctx) = page_of(&s).unwrap();
                        parse_key_page(&b, no, &ctx).expect("a seed page the parser rejects");
                        out.push(s);
                    }
                }
            }
        }
    }
    out
}

/// Every accessor of `v` against the entries `kp` holds.
fn read(page: &PageBuf, kp: &KeyPage, v: &KeyPageView<'_>, probes: &[Vec<u8>]) {
    let es = kp.entries();
    let n = es.len();
    assert_eq!(v.len(), n);
    assert_eq!(
        (
            v.page_no(),
            v.flags(),
            v.run_pages(),
            v.run_len(),
            v.front()
        ),
        (
            kp.page_no(),
            kp.flags(),
            kp.run_pages(),
            kp.run_len(),
            kp.front()
        )
    );
    assert_eq!((v.codec(), v.dict()), (kp.codec(), kp.dict()));
    assert_eq!(
        (v.cont_prev(), v.cont_next()),
        (kp.cont_prev(), kp.cont_next())
    );
    let mut scratch = PageEntry {
        key: Vec::new(),
        seq: 0,
        kind: ValueKind::Inline,
        same_key: false,
        value: ValueLoc::None,
    };
    let (mut select, mut wanted) = ([0u64; 4], 0u64);
    for (i, e) in es.iter().enumerate() {
        assert_eq!(v.entry(i), *e, "entry {i}");
        v.entry_into(i, &mut scratch);
        assert_eq!(scratch, *e, "entry_into {i}");
        match v.value(i) {
            ValueLoc::Inline { start, end } => {
                std::hint::black_box(&page[start..end]);
            }
            ValueLoc::Run { start, end } => {
                assert!(
                    start < end && end <= kp.run_len(),
                    "entry {i}: {start}..{end}"
                );
                if i % 3 != 1 {
                    select[i / 64] |= 1 << (i % 64);
                    for p in start / 4096..=(end - 1) / 4096 {
                        wanted |= 1 << p;
                    }
                }
            }
            ValueLoc::Large(_) | ValueLoc::None => {}
        }
    }
    let run = |e: &PageEntry| matches!(e.kind, ValueKind::Run | ValueKind::PackedRun);
    assert_eq!(v.all_run(), es.iter().all(run));
    assert_eq!(v.wanted_pages(&select), wanted);
    for key in probes {
        assert_eq!(
            v.seek(key),
            es.partition_point(|e| e.key < *key),
            "seek {key:x?}"
        );
        let at = es.iter().position(|e| e.key == *key);
        assert_eq!(v.find(key), at, "find {key:x?}");
        for snap in [
            0,
            at.map_or(MAX_SEQ, |i| es[i].seq.saturating_sub(1)),
            MAX_SEQ,
        ] {
            let want = es.iter().position(|e| e.key == *key && e.seq <= snap);
            assert_eq!(v.get(key, snap), want, "get {key:x?} at {snap}");
        }
    }
    assert_eq!(v.ilv(), kp.ilv());
    for j in (0..=v.ilv().map_or(0, |r| r.covered)).chain([u32::MAX]) {
        assert_eq!(v.covered_page(j), kp.covered_page(j), "covered_page {j}");
        assert_eq!(v.covered_hash(j), kp.covered_hash(j), "covered_hash {j}");
    }
    for j in [0, kp.run_pages(), u32::MAX] {
        let (a, b) = (v.verify_run_page(j, page), kp.verify_run_page(j, page));
        assert_eq!(a.is_ok(), b.is_ok(), "verify_run_page {j}");
    }
}

/// Keys around the page's own (at most 12 entries of it), and the ends of the key space.
fn probes(es: &[PageEntry]) -> Vec<Vec<u8>> {
    let mut out = vec![Vec::new(), vec![0xFF; 1100]];
    for e in es.iter().step_by(es.len().div_ceil(12)) {
        out.push(e.key.clone());
        out.push([&e.key[..], &[0]].concat());
        if let Some((&last, rest)) = e.key.split_last() {
            out.push(rest.to_vec());
            out.push([rest, &[last.wrapping_add(1)]].concat());
        }
    }
    out
}

fn rejected<T>(who: &str, r: Result<T, Error>) -> bool {
    match r {
        Ok(_) => false,
        Err(Error::Corruption(_)) => true,
        Err(e) => panic!("{who}: not Corruption: {e:?}"),
    }
}

fuzz_target!(
    init: write_seeds(&seeds()),
    |data: &[u8]| {
        let Some((page, page_no, ctx)) = page_of(data) else {
            return;
        };
        if cfg!(feature = "plant") {
            planted_key_pass(&page, page_no, &ctx);
        }
        let parsed = parse_key_page(&page, page_no, &ctx);
        let probes = parsed.as_ref().map_or(Vec::new(), |kp| probes(kp.entries()));
        tally(parsed.is_ok());
        for k in KERNELS.iter() {
            let view = KeyPageView::parse_with_kernels(&page, page_no, &ctx, k);
            let bad = rejected("validate_key_page", validate_key_page(&page, page_no, &ctx, k));
            assert_eq!(bad, parsed.is_err(), "{}: verdicts differ: {parsed:?}", k.level());
            assert_eq!(bad, view.is_err(), "{}: the view differs", k.level());
            let (Ok(kp), Ok(view)) = (&parsed, &view) else {
                continue;
            };
            read(&page, kp, view, &probes);
            read(&page, kp, &KeyPageView::trusted(&page, page_no, k), &probes);
            let keys = test_check(&page, page_no, &ctx, None, k, true).unwrap().1.unwrap();
            assert!(keys.iter().eq(kp.entries().iter().map(|e| &e.key)), "collected keys");
        }
        rejected("parse_key_page", parsed);
    }
);
