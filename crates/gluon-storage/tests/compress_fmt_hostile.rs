//! Hostile key pages, one test per rule F1-F9 (named as in `gluon_storage::verify::Rule`), each
//! rejected with `Corruption` (never a panic) by every parser at every SIMD level, next to the
//! valid page it was made from (accepted). F6, F7 and F9 are checked when a value is decoded, not
//! when its page is read: their pages are accepted and the packed value fails to decode through
//! `ValueDecoder`, leaving `out` empty.
//!
//! The pages are written by the independent encoder of
//! `tests/compress_page_util`; stored bytes are synthetic (non-zero noise)
//! where only page-in rules are under test. `(C, O)` = (512, 0) unless a
//! case says otherwise; the table's codec context is `codec_mask` bit 4 and
//! one dictionary (slot 1, [`ID1`]).
//!
//! The canary (`--cfg gluon_canary`, `Canary::SkipAuxCheck`) plants a
//! parser that skips F4's `aux` check: it must fail [`f4_aux_cases`].
//!
//! Random edits: `GLUON_CB_SEED` replays one seed, otherwise seeds
//! `0..GLUON_CB_SEEDS` (default 8). Every failure names its seed.

mod compress_page_util;
mod ilv_page_util;

use compress_page_util::*;
use gluon_storage::key::Kind;

const C: usize = 512;
const O: usize = 0;
/// The test table's slot-1 `dict_id` (its low and high halves differ).
const ID1: u64 = 0x1122_3344_5566_7788;
const ID2: u64 = 0x99AA_BBCC_DDEE_FF01;

// ───────────────────────────── pages ─────────────────────────────

fn noise(seed: u64, len: usize) -> Vec<u8> {
    Mix(seed).bytes(len)
}

fn e(key: &str, seq: u64, v: V) -> Ent {
    ent(key.as_bytes(), seq, v)
}

/// The mixed base page: kinds 0, 2, 1, 5, 4, 0 (n = 6, lanes 6..16
/// unused).
fn mixed() -> PageSpec {
    PageSpec::runs(
        0,
        vec![
            e("h/000", 10, V::Inline(noise(1, 30))),
            e("h/001", 11, V::Packed(noise(2, 100))),
            e("h/002", 12, V::Tomb),
            e("h/003", 13, V::PackedRun(noise(3, 800))),
            e("h/004", 14, V::Run(noise(4, 900))),
            e("h/005", 15, V::Inline(noise(5, 10))),
        ],
    )
    .with_dict(1, ID1)
}

/// The same entries with no packed kind (kinds 0, 0, 1, 4, 4, 0).
fn plain() -> PageSpec {
    let mut s = mixed();
    s.entries[1].v = V::Inline(noise(2, 100));
    s.entries[3].v = V::Run(noise(3, 800));
    s
}

/// The mixed page as an ILV page at `p` 0 (`head` 0).
fn mixed_ilv() -> PageSpec {
    let s = mixed();
    PageSpec::ilv(0, s.entries, 0, 0).with_dict(1, ID1)
}

/// A page of `h/000` (inline 20 B) and one target entry: `h/001`, or an
/// older version of `h/000` when `same`.
fn one(v: V, same: bool) -> PageSpec {
    let mut t = if same {
        e("h/000", 5, v)
    } else {
        e("h/001", 11, v)
    };
    t.same_key = same;
    PageSpec::runs(0, vec![e("h/000", 10, V::Inline(noise(9, 20))), t]).with_dict(1, ID1)
}

fn cx_of(s: &PageSpec, c: usize, o: usize, codec: CodecContext) -> TableContext {
    ctx(s.ilv, s.last_page() + 1, c, o, codec)
}

fn cx(s: &PageSpec) -> TableContext {
    cx_of(s, C, O, codec_one(ID1))
}

#[track_caller]
fn ok(s: &PageSpec, what: &str) {
    accept(&encode(s).page, s.page_no, &cx(s), what);
}

#[track_caller]
fn bad(s: &PageSpec, what: &str) {
    reject(&encode(s).page, s.page_no, &cx(s), what);
}

/// A page edited after encoding, resealed.
fn edited(s: &PageSpec, f: impl FnOnce(&mut PageBuf)) -> PageBuf {
    let mut b = encode(s).page;
    f(&mut b);
    reseal(&mut b);
    b
}

fn kinds_at(i: usize) -> usize {
    0x80 + 128 * (i / 16) + 0x70 + i % 16
}

// ───────────────────────────── F1 ─────────────────────────────

/// F1: the trailer codec is 0 or 4; any other, 1 (retired) among them, is
/// refused as another version's.
#[test]
fn f1_codec_other_than_0_and_4_is_rejected() {
    ok(&mixed(), "mixed, codec 4");
    ok(&mixed_ilv(), "mixed ILV, codec 4");
    for codec in [1u8, 2, 3, 5, 0x84, 0xFF] {
        let mut s = mixed();
        s.codec_force = Some(codec);
        bad(&s, &format!("codec {codec}"));
        let mut s = mixed_ilv();
        s.codec_force = Some(codec);
        bad(&s, &format!("ILV, codec {codec}"));
    }
}

/// F1: codec 4 needs bit 4 of the footer's `codec_mask`.
#[test]
fn f1_codec_4_needs_mask_bit_4() {
    let s = mixed();
    let page = encode(&s).page;
    for mask in [0u8, 0b01, 0b10, 0b100, 0x80] {
        let codec = CodecContext {
            codec_mask: mask,
            ..codec_one(ID1)
        };
        reject(
            &page,
            0,
            &cx_of(&s, C, O, codec),
            &format!("codec_mask {mask:#x}"),
        );
    }
    accept(
        &page,
        0,
        &cx_of(&s, C, O, codec_one(ID1)),
        "codec_mask 1 << 4",
    );
}

fn fs_with(
    pages: &[PageBuf],
) -> (
    std::sync::Arc<dyn gluon_storage::fs::Fs>,
    std::path::PathBuf,
) {
    use gluon_storage::fs::{Fs, SimFs};
    use std::path::Path;
    let fs: std::sync::Arc<dyn Fs> = std::sync::Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("db")).expect("mkdir");
    let path = Path::new("db").join("t.gtb");
    let mut f = fs.create(&path).expect("create");
    f.append(pages.as_flattened()).expect("append");
    f.sync().expect("sync");
    fs.sync_dir(Path::new("db")).expect("sync_dir");
    (fs, path)
}

/// F1: on a page that is not a key page (a filter page, an index page, the footer) codec and `dict`
/// stay 0: a table with either byte set on one of them, resealed, fails to open with `Corruption`.
/// Codecs 1 and 2, which no page has, are `UnsupportedVersion` on an index page or the footer.
#[test]
fn f1_non_key_pages_have_codec_and_dict_0() {
    use gluon_storage::table2::{MemSink, Table2, Table2Builder, Table2Options, parse_footer};
    let mut b = Table2Builder::new(MemSink::default(), Table2Options::default(), ID).expect("new");
    let mut g = Mix(0xCB_F1);
    for i in 0..600u32 {
        b.add(
            format!("f1/{i:05}").as_bytes(),
            9,
            Kind::Value,
            &g.bytes(40),
        )
        .expect("add");
    }
    let (sink, meta) = b.finish().expect("finish");
    let pages = sink.pages;
    let n = pages.len() as u32;
    let f = parse_footer(&pages[n as usize - 1], n, &ID).expect("footer");
    let (fs, path) = fs_with(&pages);
    gluon_storage::table2::Table2::open(&fs, &path, n, ID).expect("the clean table opens");
    let targets = [
        ("filter", f.filter_first),
        ("index", f.index_first),
        ("index root", f.index_root),
        ("footer", n - 1),
    ];
    for (what, p) in targets {
        for (at, v) in [
            (T_CODEC, 4u8),
            (T_CODEC, 1),
            (T_CODEC, 2),
            (T_DICT, 1),
            (T_DICT + 1, 1),
        ] {
            let mut t = pages.clone();
            t[p as usize][at] = v;
            reseal(&mut t[p as usize]);
            let (fs, path) = fs_with(&t);
            let r = no_panic(|| Table2::open(&fs, &path, n, ID).map(|_| ()))
                .unwrap_or_else(|p| panic!("{what}: open panicked: {p}"));
            let newer = at == T_CODEC && v != 4 && what != "filter";
            let what = format!("{what} page {p}: byte {at:#x} = {v}");
            match r {
                Err(e) => compress_page_util::fmta_util::check_refusal(&e, newer, &what),
                Ok(()) => panic!("{what}: accepted"),
            }
        }
    }
    drop(meta);
}

// ───────────────────────────── F2 ─────────────────────────────

/// F2: codec ≠ 0 exactly when a used lane is kind 2 or 5; codec 0 implies
/// `dict` 0 and `aux` 0.
#[test]
fn f2_codec_exactly_when_packed() {
    // Packed lanes under codec 0 (with and without dict/aux).
    for (dict, aux) in [(0u16, 0u32), (1, ID1 as u32)] {
        for s0 in [mixed(), mixed_ilv()] {
            let mut s = s0;
            s.codec_force = Some(0);
            s.dict_force = Some(dict);
            s.aux_force = Some(aux);
            bad(&s, &format!("packed lanes, codec 0, dict {dict}"));
        }
    }
    // Only kind 2, only kind 5: still codec 4 required.
    let only2 = one(V::Packed(noise(7, 50)), false);
    let only5 = one(V::PackedRun(noise(8, 700)), false);
    ok(&only2, "one kind 2 lane");
    ok(&only5, "one kind 5 lane");
    for s0 in [only2, only5] {
        let mut s = s0;
        s.codec_force = Some(0);
        s.dict_force = Some(0);
        s.aux_force = Some(0);
        bad(&s, "one packed lane, codec 0");
    }
    // No packed lane under codec 4 (with the slot and its aux, or none).
    for (dict, aux) in [(1u16, ID1 as u32), (0, 0)] {
        let mut s = plain();
        s.codec_force = Some(4);
        s.dict_force = Some(dict);
        s.aux_force = Some(aux);
        bad(&s, &format!("no packed lane, codec 4, dict {dict}"));
    }
    // Codec 0 with dict or aux.
    ok(&plain(), "plain, codec 0");
    for (dict, aux) in [(1u16, 0u32), (0, ID1 as u32), (1, ID1 as u32), (0, 1)] {
        let mut s = plain();
        s.dict_force = Some(dict);
        s.aux_force = Some(aux);
        bad(&s, &format!("codec 0, dict {dict}, aux {aux:#x}"));
    }
}

// ───────────────────────────── F3 ─────────────────────────────

/// F3: kinds 2 and 5 never on an unused lane (lanes 6..16 of the mixed
/// page).
#[test]
fn f3_packed_kind_on_an_unused_lane() {
    let s = mixed();
    ok(&s, "mixed");
    for lane in [6usize, 7, 15] {
        for code in [2u8, 5] {
            let b = edited(&s, |b| b[kinds_at(lane)] = code);
            reject(&b, 0, &cx(&s), &format!("lane {lane} kind {code}"));
        }
    }
}

// ───────────────────────────── F4 ─────────────────────────────

/// F4: `dict` ≤ `dict_count`.
#[test]
fn f4_dict_above_dict_count() {
    for (count, dict) in [(1u8, 2u16), (1, 9), (0, 1), (8, 9), (1, 0xFFFF)] {
        let mut ids = [0u64; 8];
        for (i, id) in ids.iter_mut().enumerate().take(count as usize) {
            *id = ID1 + i as u64;
        }
        let codec = CodecContext {
            codec_mask: 1 << 4,
            dict_count: count,
            dict_ids: ids,
        };
        let mut s = mixed();
        s.dict_force = Some(dict);
        // Even with an `aux` that some slot's id would give.
        s.aux_force = Some(ID1 as u32);
        let b = encode(&s).page;
        reject(
            &b,
            0,
            &cx_of(&s, C, O, codec),
            &format!("dict {dict} of {count}"),
        );
    }
    // The same with `aux` 0, so only the `dict` > `dict_count` check can reject (an `aux` that no
    // slot's id gives would fail the aux check first). A parser without the count check accepts
    // these.
    for (count, dict) in [(1u8, 2u16), (0, 1), (8, 9)] {
        let mut ids = [0u64; 8];
        for (i, id) in ids.iter_mut().enumerate().take(count as usize) {
            *id = ID1 + i as u64;
        }
        let codec = CodecContext {
            codec_mask: 1 << 4,
            dict_count: count,
            dict_ids: ids,
        };
        let mut s = mixed();
        s.dict_force = Some(dict);
        s.aux_force = Some(0);
        let b = encode(&s).page;
        reject(
            &b,
            0,
            &cx_of(&s, C, O, codec),
            &format!("dict {dict} of {count}, aux 0"),
        );
    }
    // Slots 2 and 8 of a directory that has them.
    let mut ids = [0u64; 8];
    ids[0] = ID1;
    ids[1] = ID2;
    ids[7] = ID2 ^ 0xFFFF;
    let codec = CodecContext {
        codec_mask: 1 << 4,
        dict_count: 8,
        dict_ids: ids,
    };
    for (slot, id) in [(2u16, ID2), (8, ID2 ^ 0xFFFF)] {
        let s = mixed().with_dict(slot, id);
        accept(
            &encode(&s).page,
            0,
            &cx_of(&s, C, O, codec),
            &format!("slot {slot}"),
        );
    }
}

/// F4's `aux` rule, the cases the canary must fail: with `dict` ≥ 1, `aux`
/// equals the low 32 bits of that slot's `dict_id`; with `dict` 0, `aux` 0.
fn f4_aux_cases() {
    ok(&mixed(), "aux = low32(dict_id)");
    let no_dict = mixed().with_dict(0, 0);
    let nd_cx = cx_of(&no_dict, C, O, codec_nodict());
    accept(&encode(&no_dict).page, 0, &nd_cx, "dict 0, aux 0");
    for aux in [
        0u32,
        (ID1 >> 32) as u32,
        ID1 as u32 ^ 1,
        u32::MAX,
        ID2 as u32,
    ] {
        let mut s = mixed();
        s.aux_force = Some(aux);
        bad(&s, &format!("dict 1, aux {aux:#x}"));
    }
    for aux in [1u32, ID1 as u32] {
        let mut s = no_dict.clone();
        s.aux_force = Some(aux);
        reject(
            &encode(&s).page,
            0,
            &nd_cx,
            &format!("dict 0, aux {aux:#x}"),
        );
    }
}

#[test]
fn f4_aux_is_the_low_32_bits_of_the_slot_id() {
    f4_aux_cases();
}

// ───────────────────────────── F5 ─────────────────────────────

/// F5: a kind 5 entry's `rend` step is in `2..=65,535` (the floor isolated
/// on an older version, whose cutoff `O` = 0 passes any step).
#[test]
fn f5_kind_5_step_range() {
    for (len, same, valid) in [
        (2usize, true, true),
        (1, true, false),
        (65_535, false, true),
        (65_536, false, false),
        (C + 1, false, true),
    ] {
        let s = one(V::PackedRun(noise(len as u64, len)), same);
        let what = format!("kind 5, step {len}, same_key {same}");
        if valid { ok(&s, &what) } else { bad(&s, &what) }
    }
    // A kind 4 step of 65,536 is valid.
    ok(&one(V::Run(noise(1, 65_536)), false), "kind 4, step 65,536");
    // On an ILV page too.
    let s = one(V::PackedRun(noise(2, 65_536)), false);
    let mut t = PageSpec::ilv(0, s.entries, 0, 0).with_dict(1, ID1);
    bad(&t, "ILV kind 5, step 65,536");
    t.entries[1].v = V::PackedRun(noise(2, 65_535));
    ok(&t, "ILV kind 5, step 65,535");
}

/// F5: a kind 2 entry's `vend` step is in `2..=inline_max`.
#[test]
fn f5_kind_2_step_range() {
    for (len, valid) in [(0usize, false), (1, false), (2, true), (C, true)] {
        let s = one(V::Packed(noise(len as u64 + 1, len)), false);
        let what = format!("kind 2, step {len}");
        if valid { ok(&s, &what) } else { bad(&s, &what) }
    }
}

/// F5: kind 2 has no `rend` step and kind 5 no `vend` step: a kind 4 lane
/// recoded 2, and a kind 0 lane recoded 5, are rejected.
#[test]
fn f5_steps_on_the_wrong_column() {
    let s = mixed();
    // Lane 4 is kind 4 (step 900); lane 0 is kind 0 (30 B).
    let b = edited(&s, |b| b[kinds_at(4)] = (b[kinds_at(4)] & !7) | 2);
    reject(&b, 0, &cx(&s), "kind 2 with a rend step");
    let b = edited(&s, |b| b[kinds_at(0)] = (b[kinds_at(0)] & !7) | 5);
    reject(&b, 0, &cx(&s), "kind 5 with a vend step");
}

// ───────────────────────────── F8 ─────────────────────────────

/// [`one`] with a tombstone anchor in place of the inline one: an anchor
/// legal under every `(C, O)` (a tombstone has no class rule beyond
/// `vlen = 0`), so the target entry alone decides the page. With `C` = 0
/// the inline 20 B anchor of [`one`] breaks the class rule itself.
fn one_f8(v: V, same: bool) -> PageSpec {
    let mut s = one(v, same);
    s.entries[0].v = V::Tomb;
    s
}

/// F8: the class follows the stored length under `(C, O)`: kind 2 at or
/// under the cutoff, kind 5 above, `lim` = `O` for an older version and
/// capped at 2,048. Each row's page is accepted under its `(C, O)` with
/// the target made a tombstone (the control), so the row is decided by
/// F8 alone.
#[test]
fn f8_class_follows_the_stored_length() {
    // (C, O, same, kind, length, valid)
    let rows: &[(usize, usize, bool, u8, usize, bool)] = &[
        (512, 0, false, 2, 512, true),
        (512, 0, false, 2, 513, false),
        (512, 0, false, 5, 512, false),
        (512, 0, false, 5, 513, true),
        (512, 0, true, 2, 2, false),
        (512, 0, true, 5, 2, true),
        (512, 512, true, 2, 512, true),
        (512, 512, true, 5, 512, false),
        (512, 100, true, 2, 101, false),
        (512, 100, true, 5, 101, true),
        (2048, 0, false, 2, 2048, true),
        (2048, 0, false, 5, 2048, false),
        (2048, 0, false, 5, 2049, true),
        (0, 0, false, 2, 2, false),
        (0, 0, false, 5, 2, true),
    ];
    for &(c, o, same, kind, len, valid) in rows {
        let bytes = noise(len as u64 ^ 0x88, len);
        let v = if kind == 2 {
            V::Packed(bytes)
        } else {
            V::PackedRun(bytes)
        };
        let s = one_f8(v, same);
        let what = format!("(C, O) = ({c}, {o}), same_key {same}, kind {kind}, {len} B");
        let b = encode(&s).page;
        let x = cx_of(&s, c, o, codec_one(ID1));
        let control = one_f8(V::Tomb, same);
        accept(
            &encode(&control).page,
            0,
            &cx_of(&control, c, o, codec_one(ID1)),
            &format!("{what}: control, the target a tombstone"),
        );
        if valid {
            accept(&b, 0, &x, &what);
        } else {
            reject(&b, 0, &x, &what);
        }
    }
}

// ───────────────────────────── flags ─────────────────────────────

/// `ALL_PLAIN` is never set with a kind 2 lane, and `HAS_RUN` is set with a kind 5 lane (the parser
/// derives both).
#[test]
fn derived_flags_with_packed_lanes() {
    // A page of inline values and one kind 2, every suffix ≥ 4 bytes.
    let s = PageSpec::runs(
        0,
        vec![
            e("flag/a0000", 1, V::Inline(noise(1, 10))),
            e("flag/b0000", 2, V::Packed(noise(2, 40))),
            e("flag/c0000", 3, V::Inline(noise(3, 10))),
        ],
    )
    .with_dict(1, ID1);
    ok(&s, "inline and kind 2");
    assert_eq!(encode(&s).flags & ALL_PLAIN, 0, "fixture: ALL_PLAIN clear");
    let mut t = s.clone();
    t.flags_set = ALL_PLAIN;
    bad(&t, "ALL_PLAIN with a kind 2 lane");
    // Its kind 0 twin has ALL_PLAIN (the fixture's keys qualify).
    let mut p = s.clone();
    p.entries[1].v = V::Inline(noise(2, 40));
    p.dict = 0;
    p.dict_id = 0;
    assert_ne!(
        encode(&p).flags & ALL_PLAIN,
        0,
        "fixture: the twin is ALL_PLAIN"
    );
    ok(&p, "the kind 0 twin");
    // A page whose only out-of-line value is kind 5.
    let s = one(V::PackedRun(noise(5, 600)), false);
    assert_ne!(encode(&s).flags & HAS_RUN, 0, "fixture: HAS_RUN");
    ok(&s, "one kind 5");
    let mut t = s.clone();
    t.flags_clear = HAS_RUN;
    bad(&t, "kind 5 without HAS_RUN");
}

// ───────────────────────────── F6, F7, F9 ─────────────────────────────

/// A real packed value of `raw` (no dictionary), split into its varint and
/// its block.
fn real(raw: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let st = pack(raw, None);
    let vl = leb(raw.len() as u64).len();
    (st[..vl].to_vec(), st[vl..].to_vec())
}

/// `stored` as a kind 2 entry (≤ `C`) or a kind 5 entry, on a page with no
/// dictionary; the page must be accepted, and decoding the entry's bytes
/// (located by the parser) must give `Err` with `out` left empty.
#[track_caller]
fn decode_fails(stored: Vec<u8>, what: &str) {
    let v = if stored.len() <= C {
        V::Packed(stored.clone())
    } else {
        V::PackedRun(stored.clone())
    };
    let s = one(v, false).with_dict(0, 0);
    let en = encode(&s);
    let x = cx_of(&s, C, O, codec_nodict());
    accept(&en.page, 0, &x, what);
    let kp = parse_key_page(&en.page, 0, &x).unwrap_or_else(|e| panic!("{what}: {e}"));
    let got = stored_of(&en.page, &kp.entries()[1].value, &s, &en.value_pages);
    assert_eq!(got, stored, "{what}: the parser's stored bytes");
    for k in levels() {
        let mut d = ValueDecoder::with_level(&TableDict::none(), k.level()).expect("decoder");
        let mut out = b"left over".to_vec();
        let r = no_panic(|| d.unpack_into(&got, &mut out))
            .unwrap_or_else(|p| panic!("{what}: unpack_into panicked at {}: {p}", k.level()));
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{what}: at {}: {r:?}",
            k.level()
        );
        assert!(out.is_empty(), "{what}: at {}: out not emptied", k.level());
    }
}

/// F6: `raw_len` canonical, in `2..=65,536` and above the stored length.
#[test]
fn f6_raw_len_rules_at_decode() {
    let raw = repetitive(1500);
    let (_, block) = real(&raw);
    // Control: the real value decodes.
    {
        let mut st = leb(1500);
        st.extend_from_slice(&block);
        let s = one(V::Packed(st.clone()), false).with_dict(0, 0);
        let x = cx_of(&s, C, O, codec_nodict());
        accept(&encode(&s).page, 0, &x, "control");
        let mut d = ValueDecoder::new(&TableDict::none()).expect("decoder");
        let mut out = Vec::new();
        d.unpack_into(&st, &mut out).expect("control decodes");
        assert_eq!(out, raw, "control bytes");
    }
    let with = |v: &[u8]| {
        let mut st = v.to_vec();
        st.extend_from_slice(&block);
        st
    };
    decode_fails(with(&leb(0)), "raw_len 0");
    decode_fails(with(&leb(1)), "raw_len 1");
    decode_fails(with(&leb(65_537)), "raw_len 65,537");
    decode_fails(with(&leb(u64::MAX)), "raw_len 2^64 - 1");
    // Non-canonical: 1,500 with a redundant continuation byte.
    let mut nc = leb(1500);
    let last = nc.len() - 1;
    nc[last] |= 0x80;
    nc.push(0x00);
    decode_fails(with(&nc), "a non-canonical varint");
    // raw_len not above the stored length.
    let n = 1 + block.len();
    let mut st = leb(n as u64);
    let n2 = st.len() + block.len();
    st = leb(n2 as u64);
    st.extend_from_slice(&block);
    decode_fails(st, "raw_len equal to the stored length");
    // A varint cut short (no terminating byte).
    decode_fails(vec![0x80, 0x80], "a cut varint");
}

/// F7, F9: the decoder gets exactly the bytes after the varint, and they
/// must decode to exactly `raw_len`: a block of two bytes, one with an op
/// count of 0, one whose first match points before the value, and a `raw_len`
/// off by one fail. (Any other damage may decode, to `raw_len` wrong bytes:
/// [`flipped_and_cut_blocks_never_panic`].)
#[test]
fn f7_f9_bytes_that_are_no_block_of_raw_len() {
    for raw_len in [600usize, 20_000] {
        let mut raw = text(&mut Mix(raw_len as u64), raw_len);
        raw[..50].copy_from_slice(&noise(3, 50));
        let (vl, block) = real(&raw);
        let mk = |b: &[u8]| {
            let mut st = vl.clone();
            st.extend_from_slice(b);
            st
        };
        decode_fails(mk(&block[..2]), &format!("{raw_len}: cut to 2 bytes"));
        // The header is the op count; bit 15 is a flag up to 4,096 raw.
        let mut b = block.clone();
        b[0] = 0;
        b[1] &= if raw_len <= 4096 { 0x80 } else { 0 };
        decode_fails(mk(&b), &format!("{raw_len}: op count 0"));
        // The first match's offset ends where the tokens, one per op, begin.
        let mut b = block.clone();
        let ops = u16::from_le_bytes([b[0], b[1]]) & if raw_len <= 4096 { 0x7FFF } else { !0 };
        let tokens = b.len() - usize::from(ops);
        b[tokens - 2..tokens].fill(0xFF);
        decode_fails(mk(&b), &format!("{raw_len}: a match before the value"));
        // `raw_len` off by one against the block.
        for wrong in [raw_len - 1, raw_len + 1] {
            let mut st = leb(wrong as u64);
            st.extend_from_slice(&block);
            decode_fails(st, &format!("{raw_len}: raw_len {wrong}"));
        }
    }
}

/// A block has no checksum of its own. Whatever byte of a packed value is
/// flipped and wherever it is cut, the decoder gives exactly `raw_len` bytes
/// or `Corruption` with `out` empty, the same at every level, and never
/// panics. The values take both offset widths (up to 4,096 B without a
/// dictionary, and the rest).
#[test]
fn flipped_and_cut_blocks_never_panic() {
    let dict = dict_bytes();
    for (raw_len, with) in [
        (600usize, false),
        (4_096, false),
        (4_097, false),
        (20_000, false),
        (600, true),
        (6_000, true),
    ] {
        let raw = text(&mut Mix(raw_len as u64 ^ 0xF11), raw_len);
        let good = pack(&raw, with.then_some(&dict[..]));
        let what = format!("{raw_len} B, dictionary {with}");
        let v = if good.len() <= C {
            V::Packed(good.clone())
        } else {
            V::PackedRun(good.clone())
        };
        let id = if with { dict_id_of(&dict) } else { 0 };
        let s = one(v, false).with_dict(u16::from(with), id);
        let codec = if with { codec_one(id) } else { codec_nodict() };
        accept(&encode(&s).page, 0, &cx_of(&s, C, O, codec), &what);

        let table_dict = match with {
            true => TableDict::new(&dict).expect("dictionary"),
            false => TableDict::none(),
        };
        let mut decoders: Vec<ValueDecoder> = levels()
            .iter()
            .map(|k| ValueDecoder::with_level(&table_dict, k.level()).expect("decoder"))
            .collect();
        let mut check = |bad: &[u8], what: &str| {
            let mut first: Option<Option<Vec<u8>>> = None;
            for d in &mut decoders {
                let mut out = b"left over".to_vec();
                let r = no_panic(|| d.unpack_into(bad, &mut out))
                    .unwrap_or_else(|p| panic!("{what}: panicked: {p}"));
                let got = match r {
                    Ok(()) => {
                        let n = gluon_storage::compress::parse_raw_len(bad)
                            .expect("raw_len")
                            .0;
                        assert_eq!(out.len(), n, "{what}: not raw_len bytes");
                        Some(out)
                    }
                    Err(Error::Corruption(_)) => {
                        assert!(out.is_empty(), "{what}: out not emptied");
                        None
                    }
                    Err(e) => panic!("{what}: {e:?}, want Corruption"),
                };
                match &first {
                    None => first = Some(got),
                    Some(f) => assert!(*f == got, "{what}: the levels disagree"),
                }
            }
            first.flatten()
        };
        assert_eq!(check(&good, &what).as_ref(), Some(&raw), "{what}: control");
        let mut errors = 0;
        for at in 0..good.len() {
            for x in [0x01u8, 0x80, 0xFF] {
                let mut bad = good.clone();
                bad[at] ^= x;
                errors += u32::from(check(&bad, &format!("{what}: byte {at} ^ {x:#x}")).is_none());
            }
            errors += u32::from(check(&good[..at], &format!("{what}: cut to {at}")).is_none());
        }
        assert!(errors > 0, "test bug: {what}: no damage was an error");
    }
}

// ───────────────────────────── no panic ─────────────────────────────

fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = std::env::var("GLUON_CB_SEED") {
        return vec![s.trim().parse().expect("GLUON_CB_SEED")];
    }
    let n = std::env::var("GLUON_CB_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

/// Every one-bit flip of the header, the group columns, the `vend`/`rend`
/// columns and the trailer's codec/dict/aux of the packed pages, resealed:
/// every parser agrees at every level, a rejection is `Corruption`, and
/// none panics (`judge`).
#[test]
fn flipped_bytes_never_panic() {
    for (name, s) in [("mixed", mixed()), ("mixed ILV", mixed_ilv())] {
        let en = encode(&s);
        let x = cx(&s);
        let o = en.offs;
        let mut spots: Vec<usize> = (0..0x80 + 128).collect();
        spots.extend(o.vend_off..o.vend_off + 2 * o.n);
        spots.extend(o.rend_off..o.rend_off + 4 * o.n + 8);
        spots.extend(T_CODEC..T_DICT + 2);
        for at in spots {
            for bit in [0x01u8, 0x04, 0x80] {
                let mut b = en.page;
                b[at] ^= bit;
                reseal(&mut b);
                judge(&b, 0, &x, &format!("{name}: byte {at:#05x} ^ {bit:#04x}"));
            }
        }
    }
}

/// Random multi-byte edits of the packed pages, resealed, under the
/// table's codec context: no panic, agreement, `Corruption` only.
#[test]
fn random_edits_never_panic() {
    for seed in seeds(8) {
        let mut rng = SimRng::new(0xCB_4000 ^ seed);
        for (name, s) in [("mixed", mixed()), ("mixed ILV", mixed_ilv())] {
            let en = encode(&s);
            let x = cx(&s);
            for m in 0..150 {
                let mut b = en.page;
                for _ in 0..1 + rng.below(4) {
                    let at = rng.below(0xFF8) as usize;
                    b[at] = rng.next_u64() as u8;
                }
                reseal(&mut b);
                judge(&b, 0, &x, &format!("seed {seed}: {name}: edit {m}"));
            }
        }
    }
}

// ───────────────────────────── canary ─────────────────────────────

/// Built only with `RUSTFLAGS='--cfg gluon_canary'`: a parser that skips
/// F4's `aux` check must fail [`f4_aux_cases`].
#[cfg(gluon_canary)]
mod canary {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use gluon_storage::page::canary::{Canary, plant};

    #[test]
    fn canary_skip_aux_check_fails_f4() {
        plant(None);
        super::f4_aux_cases();
        plant(Some(Canary::SkipAuxCheck));
        let got = catch_unwind(AssertUnwindSafe(super::f4_aux_cases));
        plant(None);
        assert!(
            got.is_err(),
            "canary SkipAuxCheck: the planted bug must fail f4_aux_cases, but it passed"
        );
    }
}
