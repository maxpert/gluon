//! Packed values (FORMAT.md §6): hostile stored bytes through the engine's
//! decode path.
//!
//! Input: `[flags, raw_len - 2 (u16), block header (u16), rest of the block..]`. The target builds
//! `varint(raw_len) | header | rest`. With [`FIT`], the op count fits the block and `raw_len` is
//! what its ops add up to, so that a mutated block reaches the op loops and their last check. Flags:
//! bits 0-1 the dictionary slot (0 and 3: none), [`VERBATIM`], [`FIT`].
//!
//! Checks: no panic and nothing AddressSanitizer reports; every error is `Corruption` (or
//! `UnsupportedVersion`, which no packed value gives today); every level and
//! every decode entry gives the same bytes, or all fail.
#![no_main]

use std::cell::RefCell;
use std::sync::LazyLock;

use gluon_fuzz::{SimRng, tally, text, write_seeds};
use gluon_simd::SimdLevel;
use gluon_storage::Error;
use gluon_storage::compress::{
    MAX_DICT_LEN, Packed, TableDict, TableEncDict, ValueDecoder, ValueEncoder, ZeroDecoder,
    decoded_room, isa_for, parse_raw_len, unpack_append,
};
use libfuzzer_sys::fuzz_target;

/// The bytes after the flags are the stored bytes as they are.
const VERBATIM: u8 = 1 << 2;
/// `raw_len` is set to what the block's tokens ask for, so the block is accepted unless an offset
/// or a section is bad.
const FIT: u8 = 1 << 3;

/// Bit 15 of the header of a block of at most [`NARROW_MAX`] bytes: 12-bit offsets.
const NARROW: u16 = 1 << 15;
const NARROW_MAX: usize = 4096;
/// The most bytes one op gives.
const MAX_OP: usize = 48;

/// Whether an op takes a new offset, its literals, and the ranges of its match lengths.
type Row = (bool, usize, &'static [(usize, usize)]);

/// Tokens 0 to 237 (FORMAT.md §6).
#[rustfmt::skip]
const ROWS: [Row; 20] = [
    (true, 0, &[(5, 32)]),
    (true, 1, &[(5, 19), (30, 32)]),
    (true, 2, &[(5, 18), (30, 30), (32, 32)]),
    (true, 3, &[(5, 20), (22, 22), (28, 28), (30, 32)]),
    (true, 4, &[(5, 16), (18, 19), (21, 21), (30, 32)]),
    (true, 5, &[(5, 18), (20, 20), (25, 25), (29, 29), (32, 32)]),
    (true, 6, &[(5, 17), (19, 19), (25, 25), (28, 28)]),
    (true, 7, &[(5, 14), (16, 16)]),
    (true, 8, &[(5, 15)]),
    (true, 9, &[(5, 11)]),
    (true, 10, &[(5, 11)]),
    (true, 11, &[(5, 10)]),
    (true, 12, &[(5, 10)]),
    (true, 13, &[(5, 9)]),
    (true, 14, &[(5, 10)]),
    (true, 15, &[(5, 9)]),
    (false, 0, &[(1, 32)]),
    (false, 1, &[(5, 7), (15, 15), (32, 32)]),
    (false, 2, &[(6, 6)]),
    (false, 9, &[(7, 7)]),
];

/// For each token: whether it takes an offset from the block, and its match length.
static TOKENS: LazyLock<[(bool, usize); 256]> = LazyLock::new(|| {
    // Tokens 238 and up have neither.
    let mut out = [(false, 0); 256];
    let ops = ROWS.iter().flat_map(|&(new, _, lens)| {
        lens.iter()
            .flat_map(move |&(a, b)| (a..=b).map(move |m| (new, m)))
    });
    for (t, op) in out.iter_mut().zip(ops) {
        *t = op;
    }
    out
});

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
    /// One context per dictionary.
    own: Vec<ValueDecoder>,
}

thread_local! {
    static LEVELS: RefCell<Vec<Level>> = RefCell::new(
        SimdLevel::available()
            .into_iter()
            .map(|l| Level {
                isa: isa_for(l).unwrap(),
                own: DICTS.iter().map(|d| ValueDecoder::with_level(&d.table, l).unwrap()).collect(),
            })
            .collect(),
    );
    static ZERO: RefCell<ZeroDecoder> = RefCell::new(ZeroDecoder::new().unwrap());
}

/// `varint(raw_len)`, the block's `header`, its `rest`.
fn stored(raw_len: usize, header: u16, rest: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + rest.len());
    let mut v = raw_len;
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    out.extend_from_slice(&header.to_le_bytes());
    out.extend_from_slice(rest);
    out
}

/// The raw length a block unpacks to, and its header with an op count that fits `rest`. `None` if
/// the offsets do not fit, or the block is too long for its header.
fn fit(header: u16, rest: &[u8]) -> Option<(usize, u16)> {
    let narrow = header & NARROW != 0;
    let mut n_ops = usize::from(header & !NARROW);
    if cfg!(feature = "plant-alloc") {
        // An allocation sized from an unchecked field.
        std::hint::black_box(Vec::<[u8; MAX_OP]>::with_capacity(n_ops));
    }
    if !cfg!(feature = "plant") {
        n_ops = n_ops.min(rest.len());
    }
    // With `plant`, an op count past the block is not checked.
    let tokens = &rest[rest.len() - n_ops..];
    let (mut n_off, mut matches) = (0, 0);
    for &t in tokens {
        let (new, len) = TOKENS[usize::from(t)];
        n_off += usize::from(new);
        matches += len;
    }
    let offsets = if narrow {
        (3 * n_off).div_ceil(2)
    } else {
        2 * n_off
    };
    let raw = (rest.len() - n_ops).checked_sub(offsets)? + matches;
    if narrow && raw > NARROW_MAX {
        return None;
    }
    Some((raw, n_ops as u16 | header & NARROW))
}

/// The stored bytes and the dictionary slot of an input.
fn stored_of(data: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (&flags, rest) = data.split_first()?;
    let slot = usize::from(flags & 3) % 3;
    if flags & VERBATIM != 0 {
        return Some((rest.to_vec(), slot));
    }
    let [r0, r1, h0, h1, rest @ ..] = rest else {
        return None;
    };
    let raw_len = usize::from(u16::from_le_bytes([*r0, *r1])) + 2;
    let header = u16::from_le_bytes([*h0, *h1]);
    if flags & FIT != 0
        && let Some((raw, header)) = fit(header, rest)
    {
        return Some((stored(raw, header, rest), slot));
    }
    Some((stored(raw_len, header, rest), slot))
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
        // Long literals, then a long match: many ops each.
        let noise: Vec<u8> = (0..300).map(|_| rng.next_u64() as u8).collect();
        values.push([&noise[..], &noise[..], &noise[..]].concat());
        for v in values {
            let mut stored = Vec::new();
            if let Packed::Stored(_) = enc.pack(&v, dict.as_ref(), 0, &mut stored) {
                let (raw, at) = parse_raw_len(&stored).unwrap();
                let block = &stored[at..];
                let [lo, hi] = ((raw - 2) as u16).to_le_bytes();
                for flags in [0, FIT] {
                    let mut s = vec![slot as u8 | flags, lo, hi];
                    s.extend_from_slice(block);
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
                let mut out = b"kept".to_vec();
                let r = unpack_append(&stored, &dict.table, &mut out);
                assert_eq!(&out[..4], b"kept");
                assert!(r.is_ok() || out.len() == 4, "bytes left after an error");
                check("unpack_append", r.map(|()| out.split_off(4)));
                // An unreserved context: its buffer ends just past this block, so
                // AddressSanitizer sees a write that a reserved one's room would hide.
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
