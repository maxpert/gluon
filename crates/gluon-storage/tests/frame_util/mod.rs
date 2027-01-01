//! Building frame tables in memory, a model of what they must answer, and
//! [`decode`], a plain reader of all their frames. It is written from the text of
//! the format and shares no code with the writer or the reader of the crate.

#![allow(dead_code)]

use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::compress::{Codec, TableEncDict, train};
use gluon_storage::fs::ReadableFile;
use gluon_storage::key::{Kind, MAX_SEQ};
use gluon_storage::page::{ObjectIdentity, PageBuf};
use gluon_storage::table::{BuiltTable, Footer, Got, Reader, Table, TableBuilder, TableOptions};
use gluon_storage::table_base::sink::MemSink;

pub const PAGE: usize = 4096;

pub const ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"frame-table-test",
    origin_shard: 3,
    object_id: 77,
    nonce: 0x1234_5678_9ABC_DEF0,
};

/// A row; `None`: a tombstone.
#[derive(Debug, Clone)]
pub struct Row {
    pub key: Vec<u8>,
    pub seq: u64,
    pub value: Option<Vec<u8>>,
}

pub fn row(key: impl AsRef<[u8]>, seq: u64, value: impl Into<Vec<u8>>) -> Row {
    Row {
        key: key.as_ref().to_vec(),
        seq,
        value: Some(value.into()),
    }
}

pub fn tomb(key: impl AsRef<[u8]>, seq: u64) -> Row {
    Row {
        key: key.as_ref().to_vec(),
        seq,
        value: None,
    }
}

/// Bytes that do not pack.
pub fn noise(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.extend_from_slice(&x.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes());
    }
    out.truncate(len);
    out
}

/// Bytes that pack to about a third.
pub fn text(seed: u64, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len + 64);
    let mut i = seed;
    while out.len() < len {
        let id = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        out.extend_from_slice(
            format!("{{\"user\":{id},\"state\":\"active\",\"city\":\"Karachi\"}},").as_bytes(),
        );
        i += 1;
    }
    out.truncate(len);
    out
}

pub fn options(codec: Codec) -> TableOptions {
    TableOptions {
        codec,
        ..TableOptions::default()
    }
}

pub fn dictionary() -> Arc<TableEncDict> {
    let samples: Vec<Vec<u8>> = (0..1000).map(|i| text(i * 1000, 400)).collect();
    let refs: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
    Arc::new(train(&refs, 64).unwrap().expect("a dictionary"))
}

pub struct Built {
    pub pages: Vec<PageBuf>,
    pub meta: BuiltTable,
}

pub fn fill(b: &mut TableBuilder<MemSink>, rows: &[Row]) {
    for r in rows {
        let kind = if r.value.is_some() {
            Kind::Value
        } else {
            Kind::Tombstone
        };
        b.add(&r.key, r.seq, kind, r.value.as_deref().unwrap_or(&[]))
            .unwrap();
    }
}

pub fn build(rows: &[Row], codec: Codec, dict: Option<Arc<TableEncDict>>) -> Built {
    let mut b = TableBuilder::new(MemSink::default(), options(codec), ID, dict);
    fill(&mut b, rows);
    let (sink, meta) = b.finish().unwrap();
    Built {
        pages: sink.pages,
        meta,
    }
}

/// A file in memory that records its reads and can be changed.
#[derive(Debug)]
pub struct Mem {
    bytes: Mutex<Vec<u8>>,
    reads: Mutex<Vec<(u64, usize)>>,
    outside: AtomicBool,
}

impl Mem {
    pub fn new(pages: &[PageBuf]) -> Arc<Mem> {
        Arc::new(Mem {
            bytes: Mutex::new(pages.as_flattened().to_vec()),
            reads: Mutex::new(Vec::with_capacity(1 << 12)),
            outside: AtomicBool::new(false),
        })
    }

    pub fn put(&self, at: usize, b: &[u8]) {
        self.bytes.lock().unwrap()[at..at + b.len()].copy_from_slice(b);
    }

    /// The reads since the last call: offset and length.
    pub fn reads(&self) -> Vec<(u64, usize)> {
        let mut r = self.reads.lock().unwrap();
        let out = r.clone();
        r.clear();
        out
    }

    /// Whether a read went past the end of the file.
    pub fn outside(&self) -> bool {
        self.outside.load(Ordering::Relaxed)
    }
}

impl ReadableFile for Mem {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let b = self.bytes.lock().unwrap();
        self.reads.lock().unwrap().push((offset, buf.len()));
        let at = offset as usize;
        match b.get(at..at + buf.len()) {
            Some(b) => buf.copy_from_slice(b),
            None => {
                self.outside.store(true, Ordering::Relaxed);
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
        }
        Ok(())
    }

    fn len(&self) -> u64 {
        self.bytes.lock().unwrap().len() as u64
    }
}

pub fn open(b: &Built) -> (Table, Arc<Mem>) {
    let mem = Mem::new(&b.pages);
    let t = Table::open(mem.clone(), b.meta.pages, &ID).unwrap();
    assert_eq!(t.footer(), &b.meta.footer);
    mem.reads();
    (t, mem)
}

/// What `rows` answer for `key` at `snapshot`.
pub fn answer(rows: &[Row], key: &[u8], snapshot: u64) -> (Got, Vec<u8>) {
    let first = rows.partition_point(|r| r.key.as_slice() < key);
    let found = rows[first..]
        .iter()
        .take_while(|r| r.key == key)
        .find(|r| r.seq <= snapshot);
    match found {
        None => (Got::Absent, Vec::new()),
        Some(Row {
            seq, value: None, ..
        }) => (Got::Tombstone { seq: *seq }, Vec::new()),
        Some(Row {
            seq,
            value: Some(v),
            ..
        }) => (
            Got::Value {
                seq: *seq,
                len: v.len(),
            },
            v.clone(),
        ),
    }
}

/// `part` of `v`, as far as it goes.
pub fn cut(v: &[u8], part: &Range<usize>) -> Vec<u8> {
    let to = part.end.min(v.len());
    v[part.start.min(to)..to].to_vec()
}

/// Every version of every key, just below each, and `u64::MAX`-like
/// snapshots, against the model.
pub fn check_all(t: &Table, rows: &[Row]) {
    let (mut r, mut out) = (Reader::default(), Vec::new());
    for x in rows {
        for snapshot in [MAX_SEQ, x.seq, x.seq.saturating_sub(1)] {
            let got = t.get(&x.key, snapshot, &mut r, &mut out).unwrap();
            let (want, value) = answer(rows, &x.key, snapshot);
            assert_eq!(got, want, "{:?} at {snapshot}", x.key);
            assert!(out == value, "{:?} at {snapshot}: other bytes", x.key);
        }
    }
}

/// Seals a page again after a change.
pub fn reseal(p: &mut PageBuf) {
    let sealed: &[u8; 4088] = p[..4088].try_into().unwrap();
    let h = gluon_simd::kernels().xxh3_4088(sealed, ID.seed());
    p[4088..].copy_from_slice(&h.to_le_bytes());
}

/// Writes the checksum of the frame at `at` of its page `p`, number `page`, again
/// after a change.
pub fn reseal_frame(p: &mut PageBuf, page: usize, at: usize) {
    let place = (page * PAGE + at) as u64 / 16;
    let h = xxh(&p[at + 8..], ID.seed() ^ place);
    p[at..at + 8].copy_from_slice(&h.to_le_bytes());
}

pub fn u16_at(b: &[u8], at: usize) -> usize {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap()).into()
}

pub fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize
}

pub fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// An end value, as its frame or as the note has it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct End {
    /// Counted from the start of the frame's first page.
    pub at: usize,
    pub raw: usize,
    pub same_key: bool,
    pub slot: u8,
    pub lens: Vec<usize>,
}

/// A frame of [`decode`].
#[derive(Debug)]
pub struct Frame {
    /// Its first byte in the file, and that of the next frame.
    pub at: usize,
    pub end: usize,
    /// The key block, unpacked.
    pub key_block: Vec<u8>,
    pub slot: u8,
    pub rows: Vec<Row>,
    /// Each value block: its first row with bytes, stored and unpacked bytes.
    pub blocks: Vec<(usize, usize, usize)>,
    pub value: Option<End>,
    /// Free bytes: behind its blocks in the first page, or between an end value
    /// that passes it and the next frame.
    pub free: usize,
}

impl Frame {
    pub fn page(&self) -> usize {
        self.at / PAGE
    }
}

fn xxh(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

/// Unpacks a block of `raw` bytes; one that takes as many is stored as it is.
pub fn unpack(stored: &[u8], raw: usize, dict: &[u8]) -> Vec<u8> {
    if stored.len() == raw {
        return stored.to_vec();
    }
    assert!(stored.len() < raw, "{} stored for {raw}", stored.len());
    let mut out = Vec::new();
    let dict = simdlz::Dict::new(dict).unwrap();
    simdlz::MultiDictDecompressor::new()
        .decompress_block_append(stored, raw, &dict, &mut out)
        .unwrap();
    assert_eq!(out.len(), raw);
    out
}

/// The numbers of `w` planes of `n` bytes, lowest byte first.
fn planes(b: &[u8], w: usize, n: usize) -> Vec<u64> {
    (0..n)
        .map(|i| (0..w).fold(0, |x, p| x | u64::from(b[p * n + i]) << (8 * p)))
        .collect()
}

/// The rows of an unpacked key block without their values: key, sequence number,
/// kind bits, length. Then the packed lengths.
type Keys = (Vec<(Vec<u8>, u64, u8, usize)>, Vec<usize>);

pub fn key_block(b: &[u8]) -> Keys {
    let (n, w) = (usize::from(b[0]), usize::from(b[1]));
    let (p, r, t) = (u16_at(b, 2), u16_at(b, 4), u16_at(b, 10));
    let (flags, l, s) = (b[6], usize::from(b[7]), usize::from(b[8]));
    assert!(n > 0 && w == r.min(32) && p + r <= 1024 && flags < 8 && l <= 4 && s <= 7);
    assert_ne!(flags & 3, 2, "a width of key lengths that are not there");
    assert_eq!(b[9], 0);
    let low = u64_at(b, 12);
    let mut at = 20;
    let mut part = |len: usize| {
        at += len;
        &b[at - len..at]
    };
    let prefix = part(p);
    let heads = part(w * n);
    let lens = match flags & 3 {
        0 => vec![r as u64; n],
        1 => planes(part(n), 1, n),
        _ => planes(part(2 * n), 2, n),
    };
    let mut tails = part(t);
    let raws = planes(part(l * n), l, n);
    let seqs = planes(part(s * n), s, n);
    let kinds = if flags & 4 != 0 {
        part(n).to_vec()
    } else {
        vec![0; n]
    };
    let mut rows = Vec::new();
    for i in 0..n {
        let len = lens[i] as usize;
        let mut key = prefix.to_vec();
        for plane in 0..w {
            let x = heads[plane * n + i];
            if plane < len {
                key.push(x);
            } else {
                assert_eq!(x, 0, "a byte behind a key");
            }
        }
        let tail;
        (tail, tails) = tails.split_at(len.saturating_sub(32));
        key.extend_from_slice(tail);
        rows.push((key, low + seqs[i], kinds[i], raws[i] as usize));
    }
    assert!(tails.is_empty());
    let c = n - usize::from(rows[n - 1].3 > 16_384);
    let stored = planes(part(2 * c), 2, c);
    assert_eq!(at, b.len(), "the length of a key block");
    (rows, stored.iter().map(|&x| x as usize).collect())
}

/// The records of the note: the number of a frame, and its end value.
pub fn note(b: &Built) -> Vec<(usize, End)> {
    note_of(&b.pages)
}

/// The same, from the pages of a file.
pub fn note_of(all: &[PageBuf]) -> Vec<(usize, End)> {
    let f = all.last().unwrap();
    let (pages, index) = (u32_at(f, 0x40), u32_at(f, 0x64));
    let mut bytes = Vec::new();
    for (i, p) in all[index - pages..index].iter().enumerate() {
        let used = u32_at(p, 0);
        assert_eq!(u32_at(p, 4), 0);
        assert!(used == 4064 || i + 1 == pages, "a page that is not full");
        assert_eq!(p[0xFE8 + 12], 10, "page type");
        bytes.extend_from_slice(&p[8..8 + used]);
    }
    let (mut at, mut next, mut out) = (0, 0, Vec::new());
    while at < bytes.len() {
        let (mut frames, mut shift) = (0, 0);
        loop {
            let x = bytes[at];
            at += 1;
            frames |= usize::from(x & 127) << shift;
            shift += 7;
            if x < 128 {
                break;
            }
        }
        next += frames;
        let place = u16_at(&bytes, at);
        let raw = u32_at(&bytes, at + 2);
        let slot = bytes[at + 6];
        at += 7;
        let n = raw.div_ceil(16_384);
        let lens = (0..n).map(|i| u16_at(&bytes, at + 2 * i)).collect();
        at += 2 * n;
        let end = End {
            at: place & 0x7FFF,
            raw,
            same_key: place >> 15 == 1,
            slot,
            lens,
        };
        out.push((next - 1, end));
    }
    out
}

/// Reads all frames of a table with nothing but the footer and the note, and
/// checks every rule of the format on the way.
pub fn decode(b: &Built) -> Vec<Frame> {
    decode_pages(&b.pages, &b.meta.footer)
}

/// [`decode`] of the pages of any table, with its footer.
pub fn decode_pages(pages: &[PageBuf], footer: &Footer) -> Vec<Frame> {
    let base = &footer;
    let seed = ObjectIdentity {
        store_uuid: base.store_uuid,
        origin_shard: base.origin_shard,
        object_id: base.object_id,
        nonce: base.nonce,
    }
    .seed();
    if base.entries == 0 {
        return Vec::new();
    }
    let all = pages.as_flattened();
    let f = pages.last().unwrap();
    let (count, region) = (u32_at(f, 0x34), u32_at(f, 0x38) * PAGE);
    let dict = match &base.codec.dicts[..] {
        [] => &[][..],
        [d] => &all[region..][..d.len as usize],
        _ => panic!("more than one dictionary"),
    };
    let mut notes = note_of(pages).into_iter().peekable();
    let (mut at, mut frames) = (0, Vec::new());
    while at < region {
        let value = notes.next_if(|(no, _)| *no == frames.len()).map(|n| n.1);
        let frame = decode_one(all, at, region, value, dict, seed);
        at = frame.end;
        frames.push(frame);
    }
    assert_eq!(at, region);
    assert!(notes.next().is_none(), "a note without a frame");
    assert_eq!(frames.len(), count);
    check_index(pages, &frames);
    let sum = |f: &dyn Fn(&Frame) -> usize| frames.iter().map(f).sum::<usize>();
    let ends = |f: &Frame| usize::from(f.value.is_some());
    let end_raw = |f: &Frame| f.value.as_ref().map_or(0, |v| v.raw);
    assert_eq!(u64_at(f, 0xB0), sum(&ends) as u64, "end values");
    assert_eq!(u64_at(f, 0xB8), sum(&end_raw) as u64, "their bytes");
    assert_eq!(u32_at(f, 0xF4), sum(&|f| f.blocks.len()), "blocks");
    assert_eq!(u32_at(f, 0x3C), region / PAGE - count);
    let packed = |f: &Frame| {
        let blocks = f.blocks.iter().filter(|b| b.1 < b.2).map(|b| b.2);
        let v = f.value.iter().flat_map(|v| {
            let raw = move |i: usize| (v.raw - i * 16_384).min(16_384);
            (0..v.lens.len()).map(move |i| if v.lens[i] < raw(i) { raw(i) } else { 0 })
        });
        blocks.chain(v).sum::<usize>()
    };
    assert_eq!(u64_at(f, 0xF8), sum(&packed) as u64, "packed bytes");
    frames
}

/// A table file as its bytes say.
#[derive(Debug)]
pub struct TableFile {
    pub footer: Footer,
    pub frames: Vec<Frame>,
    pub pages: u32,
}

impl TableFile {
    /// The table with the bytes `b`, which the manifest names `id`.
    pub fn read(b: &[u8], id: &ObjectIdentity) -> Result<TableFile, String> {
        let (pages, rest) = b.as_chunks::<PAGE>();
        let last = pages.last().filter(|_| rest.is_empty());
        let last = last.ok_or_else(|| format!("{} B are not whole pages", b.len()))?;
        if last[..8] != gluon_storage::table::MAGIC {
            return Err("its last page is no footer of a table of frames".into());
        }
        let n = pages.len() as u32;
        let footer = gluon_storage::table::parse_footer(last, n, id).map_err(|e| e.to_string())?;
        Ok(TableFile {
            frames: decode_pages(pages, &footer),
            footer,
            pages: n,
        })
    }

    /// Whether a value is longer than a piece.
    pub fn has_cut_value(&self) -> bool {
        let cut = |f: &Frame| f.value.as_ref().is_some_and(|v| v.raw > 16_384);
        self.frames.iter().any(cut)
    }

    /// Every row in internal order.
    pub fn rows(&self) -> impl Iterator<Item = &Row> {
        self.frames.iter().flat_map(|f| &f.rows)
    }
}

/// The checksum of the stored bytes `b` of a piece; the list has number `u32::MAX`.
pub fn piece_sum(key: &[u8], seq: u64, no: u32, b: &[u8]) -> u64 {
    piece_sum_of(ID.seed(), key, seq, no, b)
}

fn piece_sum_of(seed: u64, key: &[u8], seq: u64, no: u32, b: &[u8]) -> u64 {
    let mut s = gluon_storage::key::key_hash(key).to_le_bytes().to_vec();
    s.extend_from_slice(&seq.to_le_bytes());
    s.extend_from_slice(&no.to_le_bytes());
    xxh(b, xxh(&s, seed))
}

/// Whether a frame starts at `at`: whether its checksum holds.
fn starts(all: &[u8], at: usize, seed: u64) -> bool {
    let page_end = (at / PAGE + 1) * PAGE;
    xxh(&all[at + 8..page_end], seed ^ (at / 16) as u64) == u64_at(all, at)
}

fn decode_one(
    all: &[u8],
    at: usize,
    region: usize,
    note: Option<End>,
    dict: &[u8],
    seed: u64,
) -> Frame {
    let page = at / PAGE * PAGE;
    let page_end = page + PAGE;
    assert!(
        at.is_multiple_of(16) && starts(all, at, seed),
        "no frame at {at}"
    );
    let (keys, raw) = (u16_at(all, at + 8), u16_at(all, at + 10));
    let (packed, keys_raw) = (raw >> 15 == 1, raw & 0x7FFF);
    let slot = all[at + 12];
    assert_eq!(all[at + 13..at + 16], [0; 3]);
    assert!((1..=16_384).contains(&keys_raw) && at + 16 + keys <= page_end);
    assert_eq!(packed, keys < keys_raw);
    let columns = unpack(&all[at + 16..at + 16 + keys], keys_raw, &[]);
    let (heads, mut stored) = key_block(&columns);
    let n = heads.len();
    for i in 1..n {
        let (a, b) = (&heads[i - 1], &heads[i]);
        assert!(a.0 < b.0 || (a.0 == b.0 && a.1 > b.1), "rows out of order");
        assert_eq!(b.2 & 2 != 0, a.0 == b.0, "the bit of the same key");
    }
    assert_eq!(heads[0].2 & 2, 0);
    let dict = if slot == 0 { &[][..] } else { dict };

    // The value blocks: a packed length opens one.
    let mut pos = at + 16 + keys;
    let mut values: Vec<Vec<u8>> = Vec::new();
    let mut blocks: Vec<(usize, usize, usize)> = Vec::new();
    let cut = heads[n - 1].3 > 16_384;
    if cut {
        stored.push(0);
    }
    let mut i = 0;
    let mut value = None;
    while i < n {
        let (len, raw) = (stored[i], heads[i].3);
        assert_eq!(heads[i].2 & !3, 0);
        assert!(heads[i].2 & 1 == 0 || raw == 0, "a delete with a value");
        if raw == 0 {
            assert_eq!(len, 0, "a packed length without bytes");
            values.push(Vec::new());
            i += 1;
            continue;
        }
        let last = i + 1 == n;
        if last && (cut || pos + len > page_end) {
            value = Some(End {
                at: pos - page,
                raw,
                same_key: heads[i].2 & 2 != 0,
                slot,
                lens: if cut { Vec::new() } else { vec![len] },
            });
            break;
        }
        assert!(len > 0, "bytes without a block");
        let mut to = i + 1;
        let mut sum = raw;
        while to < n && stored[to] == 0 && !(to + 1 == n && cut) {
            sum += heads[to].3;
            to += 1;
        }
        let one = heads[i..to].iter().filter(|h| h.3 > 0).count() == 1;
        assert!(sum <= 4096 || (one && sum <= 16_384), "a block of {sum}");
        assert!(pos + len <= page_end, "a block passes the page");
        let b = unpack(&all[pos..pos + len], sum, dict);
        let mut from = 0;
        for h in &heads[i..to] {
            values.push(b[from..from + h.3].to_vec());
            from += h.3;
        }
        blocks.push((i, len, sum));
        pos += len;
        i = to;
    }
    assert!(blocks.len() <= 16);

    // The end value: the lengths of a cut one come from the note here, and the
    // list at the end of the frame must say the same.
    let (mut end, mut passes) = (page_end, false);
    let mut free = page_end - pos;
    if let Some(v) = &mut value {
        let note = note.expect("an end value without a record");
        if cut {
            v.lens = note.lens.clone();
        }
        assert_eq!(*v, note, "the note and the frame");
        let (key, seq) = (&heads[n - 1].0, heads[n - 1].1);
        let sum = |b: &[u8], no: u32| piece_sum_of(seed, key, seq, no, b);
        let mut out = Vec::new();
        for (no, &len) in v.lens.iter().enumerate() {
            if pos + len > page_end {
                let b = &all[pos + 8..pos + 8 + len];
                assert_eq!(u64_at(all, pos), sum(b, no as u32), "piece {no}");
                pos += 8;
                passes = true;
            }
            let raw = (v.raw - no * 16_384).min(16_384);
            out.extend(unpack(&all[pos..pos + len], raw, dict));
            pos += len;
        }
        assert_eq!(out.len(), v.raw);
        values.push(out);
        let list = if cut { 2 * v.lens.len() + 8 } else { 0 };
        // The next frame starts behind it if there is room, and if its rows fit.
        let next = (pos + list).next_multiple_of(16);
        end = (pos + list).next_multiple_of(PAGE);
        if passes && PAGE - next % PAGE >= 1024 && next < region && starts(all, next, seed) {
            end = next;
        }
        if cut {
            let l = &all[end - list..end];
            let lens: Vec<usize> = (0..v.lens.len()).map(|i| u16_at(l, 2 * i)).collect();
            assert_eq!(lens, v.lens, "the list");
            assert_eq!(u64_at(l, list - 8), sum(&l[..list - 8], u32::MAX));
        }
        assert!(all[pos..end - list].iter().all(|&x| x == 0));
        free = end - list - pos;
    } else {
        assert!(note.is_none(), "a record without an end value");
        assert!(all[pos..end].iter().all(|&x| x == 0), "bytes in free room");
    }
    let rows = heads.into_iter().zip(values);
    let rows = rows.map(|((key, seq, kind, _), v)| Row {
        key,
        seq,
        value: (kind & 1 == 0).then_some(v),
    });
    Frame {
        at,
        end,
        key_block: columns,
        slot,
        rows: rows.collect(),
        blocks,
        value,
        free,
    }
}

/// The values of level 0 of the index lie one behind the other in each page.
fn check_index(pages: &[PageBuf], frames: &[Frame]) {
    let mut page = u32_at(pages.last().unwrap(), 0x64);
    let mut left = frames;
    while !left.is_empty() {
        let p = &pages[page];
        let (now, later) = left.split_at(u16_at(p, 4));
        let mut want = Vec::new();
        for f in now {
            let pages = (f.end / PAGE - f.at / PAGE) as u16;
            want.extend_from_slice(&pages.to_le_bytes());
            want.push((f.at % PAGE / 16) as u8);
            want.extend_from_slice(&[f.blocks.len() as u8, f.rows.len() as u8]);
        }
        let found = p.windows(want.len()).any(|w| w == want);
        assert!(found, "index page {page}: other values");
        (left, page) = (later, page + 1);
    }
}

/// The frames of a table, whose rows must be `rows`.
pub fn frames_of(b: &Built, rows: &[Row]) -> Vec<Frame> {
    let frames = decode(b);
    let got = frames.iter().flat_map(|f| &f.rows);
    assert_eq!(got.clone().count(), rows.len());
    for (got, want) in got.zip(rows) {
        assert_eq!((&got.key, got.seq), (&want.key, want.seq));
        assert!(got.value == want.value, "{:?}: another value", want.key);
    }
    frames
}

/// The first pages of the frames of a table.
pub fn frames(b: &Built) -> Vec<usize> {
    decode(b).iter().map(Frame::page).collect()
}
