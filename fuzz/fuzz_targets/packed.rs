//! Packed values (design 06 §3.1): hostile stored bytes through the engine's decode path.
//!
//! Input: `[flags, raw_len - 2 (u16), block type, payload..]`. The target builds
//! `varint(raw_len) | 8-byte block header | payload` with a correct `comp_len` and header check
//! (the reseal), so a mutated payload reaches the section parser and the sequence loops. Flags:
//! bits 0-1 the dictionary slot (0 and 3: none), [`VERBATIM`], [`FIT`].
//!
//! Checks: no panic and nothing AddressSanitizer reports; every error is `Corruption` (or
//! `UnsupportedVersion`, slice FMT-A ruling 10: no packed value gives it today); every
//! level and every decode entry gives the same bytes, or all fail.
#![no_main]

use std::cell::RefCell;
use std::sync::LazyLock;

use gluon_fuzz::{SimRng, le32, tally, text, write_seeds};
use gluon_simd::SimdLevel;
use gluon_storage::Error;
use gluon_storage::compress::{
    DecoderPool, MAX_DICT_LEN, Packed, TableDict, TableEncDict, ValueDecoder, ValueEncoder,
    ZeroDecoder, decoded_room, isa_for, parse_raw_len,
};
use libfuzzer_sys::fuzz_target;

/// The bytes after the flags are the stored bytes as they are: F6 and the header check.
const VERBATIM: u8 = 1 << 2;
/// `raw_len` and the zero tail are set to what the block's sequences ask for, so the block is
/// accepted unless an offset or a section is bad.
const FIT: u8 = 1 << 3;

/// Slack zero bytes a sequence block ends with (block v1, `SLACK`).
const SLACK: usize = 32;

struct Dict {
    bytes: Vec<u8>,
    table: TableDict,
    raw: simdlz::Dict,
}

/// Slot 0 (none), a small dictionary, and one of the largest length.
static DICTS: LazyLock<Vec<Dict>> = LazyLock::new(|| {
    [0, 300, MAX_DICT_LEN]
        .into_iter()
        .map(|n| {
            let bytes = text(&mut SimRng::new(n as u64), n);
            Dict {
                table: TableDict::new(&bytes).unwrap(),
                raw: simdlz::Dict::new(&bytes).unwrap(),
                bytes,
            }
        })
        .collect()
});

struct Level {
    isa: simdlz::Isa,
    /// Two contexts for three dictionaries: checkouts rebind.
    pool: DecoderPool,
    /// One context per dictionary.
    own: Vec<ValueDecoder>,
}

thread_local! {
    static LEVELS: RefCell<Vec<Level>> = RefCell::new(
        SimdLevel::available()
            .into_iter()
            .map(|l| Level {
                isa: isa_for(l).unwrap(),
                pool: DecoderPool::with_level(2, l).unwrap(),
                own: DICTS.iter().map(|d| ValueDecoder::with_level(&d.table, l).unwrap()).collect(),
            })
            .collect(),
    );
    static ZERO: RefCell<ZeroDecoder> = RefCell::new(ZeroDecoder::new().unwrap());
}

/// `varint(raw_len)`, a sealed block header, `payload`.
fn seal(raw_len: usize, typ: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(11 + payload.len());
    let mut v = raw_len;
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    let c = (payload.len() as u32).to_le_bytes();
    let h = u64::from_le_bytes([typ, 0, 0, c[0], c[1], c[2], c[3], 0]);
    const G: u64 = 0x9E37_79B9_7F4A_7C15;
    let check = (h ^ G).wrapping_mul(G) >> 56;
    out.extend_from_slice(&(h | check << 56).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// One length extra of the sequence section, a copy of simdlz's `rvarint`. `plant`: the 2-byte
/// form's end check is left out.
fn extra(ext: &[u8], at: &mut usize) -> Option<usize> {
    let b0 = usize::from(*ext.get(*at)?);
    let byte = |i: usize| -> Option<usize> {
        if cfg!(feature = "plant") {
            Some(usize::from(ext[*at + i]))
        } else {
            ext.get(*at + i).map(|&b| usize::from(b))
        }
    };
    let (v, len) = match b0 {
        0..0x80 => (b0, 1),
        0x80..0xC0 => (b0 & 0x3F | byte(1)? << 6, 2),
        0xC0..0xE0 => (b0 & 0x1F | byte(1)? << 5 | byte(2)? << 13, 3),
        _ => return None,
    };
    *at += len;
    Some(v)
}

/// The raw length a sequence block's payload decodes to, and the payload with exactly the zero
/// tail it needs.
fn fit(p: &[u8]) -> Option<(usize, Vec<u8>)> {
    let (n_seq, n_lit) = (le32(p, 0)?, le32(p, 4)?);
    let (rle, width) = (*p.get(8)? == 1, if *p.get(11)? == 1 { 1 } else { 2 });
    let (q, sec): (usize, usize) = if rle { (16, le32(p, 12)?) } else { (12, n_lit) };
    if cfg!(feature = "plant-alloc") {
        // An allocation sized from an unchecked field.
        std::hint::black_box(Vec::<u8>::with_capacity(n_lit));
    }
    let tok = p.get(q.checked_add(sec)?..)?;
    let ext = tok.get(n_seq.checked_mul(1 + width)?..)?;
    let (mut at, mut raw) = (0, n_lit);
    for &t in tok.get(..n_seq)? {
        if t >> 4 == 15 {
            extra(ext, &mut at)?;
        }
        raw += 5 + usize::from(t & 15);
        if t & 15 == 15 {
            raw += extra(ext, &mut at)?;
        }
    }
    let mut out = p[..p.len() - ext.len() + at].to_vec();
    out.resize(
        out.len() + SLACK.saturating_sub(n_seq * (1 + width) + at),
        0,
    );
    Some((raw, out))
}

/// The stored bytes and the dictionary slot of an input.
fn stored_of(data: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (&flags, rest) = data.split_first()?;
    let slot = usize::from(flags & 3) % 3;
    if flags & VERBATIM != 0 {
        return Some((rest.to_vec(), slot));
    }
    let [lo, hi, typ, payload @ ..] = rest else {
        return None;
    };
    let raw_len = usize::from(u16::from_le_bytes([*lo, *hi])) + 2;
    if flags & FIT != 0
        && let Some((raw, fitted)) = fit(payload)
    {
        return Some((seal(raw, *typ, &fitted), slot));
    }
    Some((seal(raw_len, *typ, payload), slot))
}

fn seeds() -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(1);
    let mut enc = ValueEncoder::with_level(SimdLevel::Scalar).unwrap();
    let mut out = Vec::new();
    for slot in 0..DICTS.len() {
        let dict = (slot > 0).then(|| TableEncDict::from_bytes(&DICTS[slot].bytes).unwrap());
        let mut values = vec![
            text(&mut rng, 120),
            text(&mut rng, 700),
            text(&mut rng, 3000),
            vec![b'a'; 400],
            [vec![0; 90], text(&mut rng, 200), vec![b'x'; 300]].concat(),
        ];
        // Long literals, then a long match: both length escapes.
        let noise: Vec<u8> = (0..300).map(|_| rng.next_u64() as u8).collect();
        values.push([&noise[..], &noise[..], &noise[..]].concat());
        for v in values {
            let mut stored = Vec::new();
            if let Packed::Stored(_) = enc.pack(&v, dict.as_ref(), 0, &mut stored) {
                let (raw, at) = parse_raw_len(&stored).unwrap();
                let block = &stored[at..];
                let [lo, hi] = ((raw - 2) as u16).to_le_bytes();
                for flags in [0, FIT] {
                    let mut s = vec![slot as u8 | flags, lo, hi, block[0]];
                    s.extend_from_slice(&block[8..]);
                    out.push(s);
                }
                if v.len() < 400 {
                    out.push([&[slot as u8 | VERBATIM][..], &stored].concat());
                }
            }
        }
    }
    out
}

fuzz_target!(
    init: write_seeds(&seeds()),
    |data: &[u8]| {
        let Some((stored, slot)) = stored_of(data) else {
            return;
        };
        let dict = &DICTS[slot];
        // The first decode's answer; every other must equal it.
        let mut first: Option<Option<Vec<u8>>> = None;
        let mut check = |who: &str, got: Result<Vec<u8>, Error>| {
            let got = match got {
                Ok(v) => Some(v),
                Err(Error::Corruption(_) | Error::UnsupportedVersion { .. }) => None,
                Err(e) => panic!("{who}: neither Corruption nor a newer version: {e:?}"),
            };
            match &first {
                None => first = Some(got),
                Some(f) => assert!(*f == got, "{who} disagrees with the first decode"),
            }
        };
        let parsed = parse_raw_len(&stored);
        LEVELS.with_borrow_mut(|levels| {
            for l in levels {
                let isa = l.isa;
                let mut out = Vec::new();
                let r = l.own[slot].unpack_into(&stored, &mut out);
                assert!(r.is_ok() || out.is_empty(), "bytes left after an error");
                check("ValueDecoder::unpack_into", r.map(|()| out));
                let mut ctx = l.pool.checkout(7, slot as u16, &dict.table);
                check("pool unpack_ref", ctx.unpack_ref(&stored).map(<[u8]>::to_vec));
                // An unreserved context: its buffer ends just past this block, so
                // AddressSanitizer sees a write that a pool context's room would hide.
                if let Ok((raw, at)) = parsed {
                    let mut d = simdlz::DictDecompressor::with_isa(&dict.raw, isa).unwrap();
                    let r = d.decompress_block_ref(&stored[at..], raw).map(<[u8]>::to_vec);
                    check("fresh context", r.map_err(|e| Error::Corruption(e.to_string())));
                }
            }
        });
        if slot == 0 {
            // The spare room holds 0xAA, not zeros: a byte read before it was written shows as a
            // difference. The allocation ends where the decoder's room does.
            let room = parsed.as_ref().map_or(0, |&(raw, _)| decoded_room(raw));
            let mut out = vec![0xAA; room];
            out.clear();
            let r = ZERO.with_borrow_mut(|z| z.unpack_append(&stored, &mut out));
            assert!(r.is_ok() || out.is_empty(), "bytes left after an error");
            check("ZeroDecoder", r.map(|()| out));
        }
        let ok = first.flatten();
        if let Some(v) = &ok {
            assert_eq!(v.len(), parsed.unwrap().0, "a value of another length");
        }
        tally(ok.is_some());
    }
);
