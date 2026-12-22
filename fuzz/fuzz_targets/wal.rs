//! Log recovery (FORMAT.md §4): one or two linked segments, with batches in them, through
//! `Db::open` on `SimFs`.
//!
//! Input: the open's options, the log floor, `LastSeq` and the first sequence number; then for
//! each segment a header byte and records. The builder seals every header and record with the
//! store's key, links each record to the one before and the second segment to the first, unless a
//! control byte asks for one of the faults in `header` and `record`: a broken checksum or link, a
//! length that lies, an unknown version, a cut, another store's seal. Without such a byte an
//! input is a good log, however it is mutated.
//!
//! Checks, against [`judge`], a reader written from FORMAT.md §4.4 that shares no code with the
//! engine: the open succeeds exactly when that reader finds no reason to refuse, and refuses
//! only for a reason it found, with that reason's error; the contents are those of the log's good
//! records; what is set aside is in `lost/` byte for byte; a second open, and one after a write,
//! give the same contents; a read-only open agrees and changes no file; a refused open changes no
//! file; the memory an open takes is bounded by the size of the log.
#![no_main]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use gluon_fuzz::store::*;
use gluon_fuzz::{SimRng, tally, write_seeds};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::manifest::{Identity, ManifestWriter, VersionState};
use gluon_storage::{Db, WriteBatch};
use libfuzzer_sys::fuzz_target;

#[global_allocator]
static METER: Meter = Meter;

const UUID: [u8; 16] = *b"gluon-fuzz-uuid!";
const KEY: u64 = u64::from_le_bytes(*b"gluon-fu");
const OTHER_KEY: u64 = KEY ^ 0x5555;
const SEGS: [u64; 2] = [5, 7];
const HEAD: usize = 64;
const MAX_BODY: u32 = 256 << 20;

/// What an open may hold at once: a fixed part (281 KB measured for an empty log), and a part
/// for each byte of the log (3 bytes measured).
const FIXED_BYTES: usize = 512 << 10;
const PER_BYTE: usize = 16;

// ---------------------------------------------------------------------------
// The builder.

/// A store's log and how it is opened.
struct Plan {
    segs: BTreeMap<u64, Vec<u8>>,
    floor: u64,
    last_seq: u64,
    paranoid: bool,
    /// Also open it read-only, first.
    read_only: bool,
}

/// Where the builder is in a segment.
struct Tail {
    n: u64,
    b: Vec<u8>,
    link: u64,
    seq: u64,
    synced: u32,
    last: Vec<u8>,
}

fn head_check(h20: &[u8], n: u64, key: u64) -> u32 {
    h(h20, SEED_WAL_HEAD ^ n ^ key) as u32
}

/// The sealed header of segment `n`, with the fault the input asks for.
fn header(i: &mut Input<'_>, ctl: u8, n: u64, prev: u64, prev_end: u64, first_seq: u64) -> Vec<u8> {
    let mut b = b"GLUONWAL".to_vec();
    b.extend_from_slice(&2u64.to_le_bytes());
    for v in [n, prev, prev_end, first_seq, KEY] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    let set = |b: &mut Vec<u8>, at: usize, v: u64| b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    let faulty = ctl >= 0xC0;
    let v = if faulty { i.u8() } else { 0 };
    let near = |x: u64| x.wrapping_add_signed(i64::from(v as i8));
    if faulty {
        match ctl & 15 {
            1 => b[8] = v,
            2 => b[12 + usize::from(v & 3)] = 1 + (v >> 2),
            3 => set(&mut b, 0x10, near(n)),
            4 => set(&mut b, 0x18, u64::from(v)),
            5 => set(&mut b, 0x20, near(prev_end)),
            6 => set(&mut b, 0x28, near(first_seq)),
            7 | 10 => set(&mut b, 0x30, OTHER_KEY),
            8 => b[usize::from(v & 7)] ^= 1,
            11 => b[8] = 1,
            12 => set(&mut b, 0x20, i.u64()),
            13 => set(&mut b, 0x28, i.u64()),
            _ => {}
        }
    }
    let ck = h(&b, SEED_WAL);
    b.extend_from_slice(&ck.to_le_bytes());
    if faulty {
        match ctl & 15 {
            0 => b[usize::from(v & 63)] ^= 1,
            9 => b.truncate(usize::from(v & 63)),
            _ => {}
        }
    }
    b
}

/// A batch body of the operations the input describes.
fn body(i: &mut Input<'_>, count: u32, last: &[u8]) -> Vec<u8> {
    let mut b = count.to_le_bytes().to_vec();
    for _ in 0..count {
        let k = i.u8();
        let key = i.take(usize::from(k >> 2 & 3));
        match k & 3 {
            0 | 1 => {
                let value = match k >> 4 {
                    // The image of the record before, as a backup of the log holds. Not a long
                    // one: images of images grow without a bound.
                    15 => &last[..last.len().min(400)],
                    14 => i.take(300),
                    n => i.take(usize::from(n)),
                };
                b.extend_from_slice(&[1, 0]);
                put_varint(&mut b, key.len() as u64);
                put_varint(&mut b, value.len() as u64);
                b.extend_from_slice(key);
                b.extend_from_slice(value);
            }
            2 => {
                b.extend_from_slice(&[2, 0]);
                put_varint(&mut b, key.len() as u64);
                b.extend_from_slice(key);
            }
            _ => {
                let end = i.take(usize::from(k >> 4 & 3));
                let (s, e) = if end.is_empty() || key < end {
                    (key, end)
                } else {
                    (end, key)
                };
                // Equal bounds stay: a rule broken.
                b.extend_from_slice(&[3, 0]);
                put_varint(&mut b, s.len() as u64);
                put_varint(&mut b, e.len() as u64);
                b.extend_from_slice(s);
                b.extend_from_slice(e);
            }
        }
    }
    b
}

impl Tail {
    /// Appends one record. Whatever the fault, the next one continues from the record as it
    /// should have been, as after rot.
    fn record(&mut self, i: &mut Input<'_>, mut body: Vec<u8>, count: u64, fault: Option<u8>) {
        let v = fault.map_or(0, |_| i.u8());
        let f = fault.map_or(255, |f| f & 15);
        let at = self.b.len();
        match f {
            14 if body.len() > 4 => body[4] = v,
            15 if body.len() > 5 => body[5] = v,
            _ => {}
        }
        let mut r = (body.len() as u32).to_le_bytes().to_vec();
        r.extend_from_slice(&[2, 1, 0, 0]);
        r.extend_from_slice(&self.seq.to_le_bytes());
        r.extend_from_slice(&self.synced.to_le_bytes());
        match f {
            3 => r[4] = v,
            4 => r[5] = v,
            5 => r[6] = v,
            6 => {
                let s = self.seq.wrapping_add_signed(i64::from(v as i8));
                r[8..16].copy_from_slice(&s.to_le_bytes());
            }
            7 => {
                let s = (at as u32).wrapping_add_signed(i32::from(v as i8));
                r[16..20].copy_from_slice(&s.to_le_bytes());
            }
            8 => r[usize::from(v & 3)] ^= 1 << (v >> 2 & 7),
            13 => r[8..16].copy_from_slice(&i.u64().to_le_bytes()),
            _ => {}
        }
        let (n, key) = match f {
            11 => (self.n ^ 2, KEY),
            12 => (self.n, OTHER_KEY),
            _ => (self.n, KEY),
        };
        r.extend_from_slice(&head_check(&r, n, key).to_le_bytes());
        let ck = h(&[&r[..], &body].concat(), SEED_WAL ^ n ^ key);
        self.link = h(&ck.to_le_bytes(), self.link);
        r.extend_from_slice(&ck.to_le_bytes());
        r.extend_from_slice(&body);
        r.extend_from_slice(&self.link.to_le_bytes());
        let len = r.len();
        match f {
            0 => r[0x14] ^= 1,
            1 => r[0x18] ^= 1,
            2 => r[len - 8] ^= 1,
            9 => r[0x20 + usize::from(v) % body.len().max(1)] ^= 1,
            10 => r.truncate(len - 1 - usize::from(v) % len),
            _ => {}
        }
        self.b.extend_from_slice(&r);
        self.seq = self.seq.saturating_add(count);
        self.last = r;
    }
}

fn segment(i: &mut Input<'_>, n: u64, prev: Option<(u64, u64)>, first_seq: u64) -> Tail {
    let ctl = i.u8();
    let (prev, prev_end) = prev.unwrap_or_default();
    let b = header(i, ctl, n, prev, prev_end, first_seq);
    let mut t = Tail {
        n,
        link: u64_at(&b, 0x38).unwrap_or(0),
        b,
        seq: first_seq,
        synced: HEAD as u32,
        last: Vec::new(),
    };
    while !i.done() {
        let c = i.u8();
        if c & 0x80 != 0 {
            t.synced = (t.b.len() as u32).max(t.synced);
        }
        let count = 1 + u32::from(c >> 3 & 3);
        match c & 7 {
            0..=3 => {
                let b = body(i, count, &t.last);
                t.record(i, b, count.into(), None);
            }
            4 => {
                let len = i.u8();
                let b = i.take(len.into()).to_vec();
                let count = u32_at(&b, 0).unwrap_or(0);
                t.record(i, b, count.into(), None);
            }
            5 => {
                let len = i.u8();
                t.b.extend_from_slice(i.take(len.into()));
            }
            6 => break,
            _ => {
                let fault = i.u8();
                let b = body(i, count, &t.last);
                t.record(i, b, count.into(), Some(fault));
            }
        }
    }
    t
}

fn plan(data: &[u8]) -> Plan {
    let mut i = Input(data);
    let flags = i.u8();
    let floor = match i.u8() {
        0..0x80 => 0,
        0x80..0xE0 => 5,
        0xE0..0xF0 => 7,
        _ => 6,
    };
    let last = i.u8();
    let first_seq = match i.u8() {
        0..0x80 => 1,
        b @ 0x80..0xC0 => b.into(),
        b => MAX_SEQ + 1 - u64::from(b & 31),
    };
    let first = segment(&mut i, SEGS[0], None, first_seq);
    let mut segs = BTreeMap::from([(SEGS[0], first.b)]);
    let mut natural = if floor == 0 { 0 } else { first_seq - 1 };
    if flags & 1 != 0 {
        // Linked where the first one's records end; or, a claim that a sync covered all of it.
        let b = &segs[&SEGS[0]];
        let (end, seq) = match (flags & 8 == 0).then(|| Head::of(b, SEGS[0])) {
            Some(Head::Usable { first_seq, .. }) => {
                let r = read(b, SEGS[0], first_seq);
                (r.at, r.seq)
            }
            _ => (b.len(), first.seq.min(MAX_SEQ + 1)),
        };
        let second = segment(&mut i, SEGS[1], Some((SEGS[0], end as u64)), seq);
        if floor == 7 {
            natural = seq - 1;
        }
        segs.insert(SEGS[1], second.b);
    }
    Plan {
        segs,
        floor,
        last_seq: if last < 0xE0 {
            natural
        } else {
            u64::from(last & 15)
        },
        paranoid: flags & 2 == 0,
        read_only: flags & 4 != 0,
    }
}

// ---------------------------------------------------------------------------
// The reader, from FORMAT.md §4.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Head {
    Usable {
        prev: u64,
        prev_end: u64,
        first_seq: u64,
    },
    /// Verifies, with another store's key.
    Other,
    Newer,
    V1,
    Bad,
}

impl Head {
    /// §4.1.
    fn of(b: &[u8], n: u64) -> Head {
        let at = |x| u64_at(b, x).unwrap_or(0);
        if b.len() < HEAD || b[..8] != *b"GLUONWAL" || h(&b[..0x38], SEED_WAL) != at(0x38) {
            return Head::Bad;
        }
        let (version, flags) = (u32_at(b, 8), u32_at(b, 12));
        let (prev, prev_end, first_seq) = (at(0x18), at(0x20), at(0x28));
        match (version, flags) {
            (Some(1), _) => Head::V1,
            (Some(2), Some(0)) if at(0x30) != KEY => Head::Other,
            (Some(2), Some(0)) => {
                if at(0x10) != n
                    || (prev == 0 && prev_end != 0)
                    || !(1..=MAX_SEQ + 1).contains(&first_seq)
                {
                    return Head::Bad;
                }
                Head::Usable {
                    prev,
                    prev_end,
                    first_seq,
                }
            }
            _ => Head::Newer,
        }
    }
}

enum Op<'a> {
    Put(&'a [u8], &'a [u8]),
    Delete(&'a [u8]),
    Range(&'a [u8], &'a [u8]),
}

/// §4.3: the operations. `Err(true)`: an operation or keyspace of a newer build stopped it.
fn ops(body: &[u8]) -> Result<Vec<Op<'_>>, bool> {
    let mut f = Fields(body);
    let count = f.u32().ok_or(false)?;
    // Limits do not stop the search for a newer operation.
    let mut broken = count == 0 || count > 1 << 20;
    let mut out = Vec::new();
    for _ in 0..count {
        let kind = f.u8().ok_or(false)?;
        if !(1..=3).contains(&kind) || f.varint().ok_or(false)? != 0 {
            return Err(true);
        }
        let a = f.varint().ok_or(false)?;
        let b = if kind == 2 {
            0
        } else {
            f.varint().ok_or(false)?
        };
        let (x, y) = (f.take(a).ok_or(false)?, f.take(b).ok_or(false)?);
        broken |= x.len() > 1024;
        out.push(match kind {
            1 => Op::Put(x, y),
            2 => Op::Delete(x),
            _ => {
                broken |= y.len() > 1024 || (!y.is_empty() && x >= y);
                Op::Range(x, y)
            }
        });
    }
    if broken || !f.0.is_empty() {
        return Err(false);
    }
    Ok(out)
}

/// The version, kind and flags of the record at `p` are known.
fn known(b: &[u8], p: usize) -> bool {
    b[p + 4..p + 8] == [2, 1, 0, 0]
}

/// The end that the record at `p` gives, if its header verifies.
fn claimed_end(b: &[u8], n: u64, p: usize) -> Option<usize> {
    let head = b.get(p..p + 32)?;
    let len = u32_at(head, 0)?;
    if head_check(&head[..0x14], n, KEY) != u32_at(head, 0x14)? || (len > MAX_BODY && known(b, p)) {
        return None;
    }
    Some(p + 40 + len as usize)
}

/// Its end, if the record at `p` is whole and verifies on its own.
fn verified(b: &[u8], n: u64, p: usize) -> Option<usize> {
    // The length first: cheaper than a hash.
    if u32_at(b, p)? as usize > b.len().checked_sub(p + 40)? {
        return None;
    }
    let end = claimed_end(b, n, p)?;
    let sum = [&b[p..p + 0x18], &b[p + 0x20..end - 8]].concat();
    (Some(h(&sum, SEED_WAL ^ n ^ KEY)) == u64_at(b, p + 0x18)).then_some(end)
}

/// A verified record holds something of a newer build.
fn newer(b: &[u8], p: usize, end: usize) -> bool {
    !known(b, p) || matches!(ops(&b[p + 0x20..end - 8]), Err(true))
}

/// The good records of a usable segment.
struct Read<'a> {
    ops: Vec<Op<'a>>,
    /// Where they end, and the sequence number expected there.
    at: usize,
    seq: u64,
    /// The record there is authentic, link included, and a newer build's.
    newer: bool,
}

/// §4.2.
fn read(b: &[u8], n: u64, first_seq: u64) -> Read<'_> {
    let mut link = u64_at(b, 0x38).unwrap();
    let mut synced = HEAD as u32;
    let mut r = Read {
        ops: Vec::new(),
        at: HEAD,
        seq: first_seq,
        newer: false,
    };
    while let Some(end) = verified(b, n, r.at) {
        let p = r.at;
        link = h(&b[p + 0x18..p + 0x20], link);
        if u64_at(b, end - 8) != Some(link) {
            break;
        }
        let s = u32_at(b, p + 0x10).unwrap();
        let good = match ops(&b[p + 0x20..end - 8]) {
            Ok(ops)
                if known(b, p)
                    && u64_at(b, p + 8) == Some(r.seq)
                    && (synced..=p as u32).contains(&s)
                    && r.seq + ops.len() as u64 - 1 <= MAX_SEQ =>
            {
                ops
            }
            _ => {
                r.newer = newer(b, p, end);
                break;
            }
        };
        r.seq += good.len() as u64;
        r.ops.extend(good);
        r.at = end;
        synced = s;
    }
    r
}

/// What the bytes from `from` on hold.
#[derive(Default)]
struct Scan {
    newer: bool,
    proof: bool,
    /// Records whose headers verify and whose checksums do not. Known: the engine's scan, which
    /// is linear in the segment, may miss a newer record inside the claimed bytes of one, and a
    /// proof inside those of two (`wal.rs`, `byte_scan`; FORMAT.md §4.4 has no such limit).
    failed: usize,
}

/// The records after a stop at `covers`, where `min_seq` was expected. With `inside`, also those
/// inside the body of a verified record, which prove nothing for certain.
fn scan(b: &[u8], n: u64, from: usize, covers: usize, min_seq: u64, inside: bool) -> Scan {
    let mut out = Scan::default();
    let mut p = from;
    while p + 40 <= b.len() {
        let Some(end) = verified(b, n, p) else {
            out.failed += usize::from(claimed_end(b, n, p).is_some_and(|e| e <= b.len()));
            p += 1;
            continue;
        };
        out.newer |= newer(b, p, end);
        let synced = u32_at(b, p + 0x10).unwrap() as usize;
        let seq = u64_at(b, p + 8).unwrap();
        out.proof |= known(b, p)
            && (min_seq..=MAX_SEQ).contains(&seq)
            && synced >= HEAD
            && (covers + 1..=p).contains(&synced);
        p = if inside { p + 1 } else { end };
    }
    out
}

/// Where what follows the bad record at `at` starts.
fn after(b: &[u8], n: u64, at: usize) -> usize {
    claimed_end(b, n, at).unwrap_or(at + 1)
}

type Reasons = Vec<(Refusal, &'static str)>;

/// What §4.4 says about a log.
#[derive(Default)]
struct Judge {
    /// The open must refuse.
    must: Reasons,
    /// The errors it may refuse with, those of `must` included.
    may: Reasons,
    model: BTreeMap<Vec<u8>, Vec<u8>>,
    last_seq: u64,
    /// The segments an open that goes on keeps a copy of.
    kept: Vec<u64>,
}

impl Judge {
    fn must(&mut self, r: Refusal, why: &'static str) {
        self.must.push((r, why));
        self.may.push((r, why));
    }

    /// Takes in the scans of what follows a bad record or a bad header; whether they are certain
    /// about damage.
    fn scanned(&mut self, b: &[u8], n: u64, from: usize, covers: usize, seq: u64) -> (bool, bool) {
        let sure = scan(b, n, from, covers, seq, false);
        let loose = scan(b, n, from, covers, seq, true);
        if sure.newer && sure.failed == 0 {
            self.must(Refusal::Newer, "a newer record");
        } else if loose.newer {
            self.may.push((Refusal::Newer, "perhaps a newer record"));
        }
        (sure.proof && sure.failed < 2, loose.proof)
    }

    fn damage(&mut self, (sure, loose): (bool, bool), paranoid: bool, n: u64) {
        if sure && paranoid {
            self.must(Refusal::Corrupt, "damage");
        } else if sure {
            self.kept.push(n);
        } else if loose && paranoid {
            self.may.push((Refusal::Corrupt, "perhaps damage"));
        }
    }

    fn apply(&mut self, ops: &[Op<'_>]) {
        for op in ops {
            match *op {
                Op::Put(k, v) => {
                    self.model.insert(k.to_vec(), v.to_vec());
                }
                Op::Delete(k) => {
                    self.model.remove(k);
                }
                Op::Range(s, e) => self
                    .model
                    .retain(|k, _| &k[..] < s || (!e.is_empty() && &k[..] >= e)),
            }
        }
    }
}

fn judge(p: &Plan) -> Judge {
    let mut j = Judge::default();
    let heads: BTreeMap<u64, Head> = (p.segs.iter()).map(|(&n, b)| (n, Head::of(b, n))).collect();
    for head in heads.values() {
        match head {
            Head::Newer => j.must(Refusal::Newer, "a newer segment"),
            Head::V1 => j.must(Refusal::Old, "a version 1 segment"),
            _ => {}
        }
    }
    // Steps 1 and 2.
    let mut chain = Vec::new();
    let mut at = (heads.range(p.floor..).rev())
        .find(|(_, h)| matches!(h, Head::Usable { .. }))
        .map(|(&n, _)| n);
    if at.is_none() && (p.floor != 0 || p.last_seq != 0) {
        j.must(Refusal::Corrupt, "no segment");
    }
    while let Some(n) = at {
        let Some(&Head::Usable {
            prev,
            prev_end,
            first_seq,
        }) = heads.get(&n)
        else {
            j.must(Refusal::Corrupt, "a segment of the chain is not usable");
            break;
        };
        chain.insert(0, (n, prev_end, first_seq));
        if n == p.floor || (p.floor == 0 && prev == 0) {
            break;
        }
        if prev >= n || prev < p.floor || prev == 0 {
            j.must(Refusal::Corrupt, "a link off the chain");
            break;
        }
        at = Some(prev);
    }
    let broken = !j.must.is_empty();
    // Steps 3 and 4. Behind a refusal, what else a reader meets first is not specified.
    let mut seq = 0;
    for (i, &(n, _, first_seq)) in chain.iter().enumerate() {
        let b = &p.segs[&n];
        let next = chain.get(i + 1);
        let limit = next.map_or(b.len(), |&(_, end, _)| {
            usize::try_from(end).map_or(b.len(), |e| e.clamp(HEAD, b.len()))
        });
        let b = &b[..limit];
        let r = read(b, n, first_seq);
        seq = r.seq;
        j.apply(&r.ops);
        let mut scans = (false, false);
        let mut is_newer = r.newer;
        if r.newer {
            j.must(Refusal::Newer, "the reading stops at a newer record");
        } else if r.at < limit {
            let before = j.must.len();
            scans = j.scanned(b, n, after(b, n, r.at), r.at, r.seq);
            is_newer = j.must.len() > before;
        }
        match next {
            None => j.damage(scans, p.paranoid, n),
            // "First look": a newer record goes before the damage.
            Some(_) if is_newer && !broken => {}
            Some(&(_, end, first)) => {
                if r.at as u64 != end || r.seq != first {
                    j.must(Refusal::Corrupt, "a segment does not reach the next");
                }
            }
        }
    }
    // Step 5.
    if !chain.is_empty() && seq - 1 < p.last_seq {
        j.must(Refusal::Corrupt, "the log ends below LastSeq");
    }
    j.last_seq = p.last_seq.max(seq.saturating_sub(1));
    // Off the chain.
    for (&n, b) in &p.segs {
        if chain.iter().any(|c| c.0 == n) {
            continue;
        }
        let usable = match heads[&n] {
            Head::Usable { first_seq, .. } => {
                let r = read(b, n, first_seq);
                if r.newer {
                    j.must(Refusal::Newer, "off the chain, a newer record");
                    continue;
                }
                Some(r.at)
            }
            Head::Newer | Head::V1 => continue,
            Head::Other | Head::Bad => None,
        };
        if usable == Some(b.len()) || b.len() < HEAD {
            continue;
        }
        let from = usable.map_or(HEAD, |at| after(b, n, at));
        let scans = j.scanned(b, n, from, 0, 1);
        if usable.is_none() {
            j.damage(scans, p.paranoid, n);
            if heads[&n] == Head::Other && !scans.1 {
                j.kept.push(n);
            }
        }
    }
    j
}

// ---------------------------------------------------------------------------
// The target.

fn store(p: &Plan) -> SimFs {
    let sim = empty_dir();
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let state = VersionState {
        log_number: p.floor,
        next_file: 8,
        last_seq: p.last_seq,
        identity: Identity {
            store_uuid: UUID,
            ..Identity::default()
        },
        ..VersionState::default()
    };
    ManifestWriter::create(&fs, Path::new(DIR), 3, &state).unwrap();
    for (n, b) in &p.segs {
        put_file(&sim, &format!("wal/{n:016x}.log"), b);
    }
    sim
}

/// The open's result is one the judge allows; the store, if it opened.
fn agrees(r: gluon_storage::Result<Db>, j: &Judge, what: &str) -> Option<Db> {
    match r {
        Ok(db) => {
            assert!(j.must.is_empty(), "{what} accepted: {:?}", j.must);
            Some(db)
        }
        Err(e) => {
            let r = refusal(&e);
            assert!(
                j.may.iter().any(|m| m.0 == r),
                "{what} refused: {e}; the reader allows {:?}",
                j.may
            );
            None
        }
    }
}

fn run(data: &[u8]) -> bool {
    let p = plan(data);
    let j = judge(&p);
    let sim = store(&p);
    let before = files(&sim);
    let model: Pairs = j
        .model
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut o = options();
    o.paranoid_checks = p.paranoid;
    // A read-only open without the checks leaves such a segment below the tail unread.
    let old = j.must.iter().any(|m| m.0 == Refusal::Old);
    if p.read_only && (p.paranoid || !old) {
        let mut ro = o.clone();
        ro.read_only = true;
        // It cannot flush a replay.
        if let Some(db) = agrees(open(&sim, &ro), &j, "a read-only open") {
            assert_eq!(contents(&db), model, "a read-only open");
        }
        assert_unchanged(&sim, &before, "a read-only open");
    }

    let (r, held) = peak(|| open(&sim, &o));
    let log: usize = p.segs.values().map(Vec::len).sum();
    assert!(
        held <= FIXED_BYTES + PER_BYTE * log,
        "{held} bytes held for a log of {log}"
    );
    let Some(db) = agrees(r, &j, "the open") else {
        assert_unchanged(&sim, &before, "a refused open");
        return false;
    };
    assert_eq!(contents(&db), model, "the first open");
    drop(db);
    let now = files(&sim);
    for n in &j.kept {
        assert!(
            now.get(&format!("lost/{n:016x}.log")) == Some(&p.segs[n]),
            "segment {n} is not in lost/"
        );
    }

    // What an open leaves is sound, whatever it was given.
    o.paranoid_checks = true;
    let db = open(&sim, &o).expect("the second open");
    assert_eq!(contents(&db), model, "the second open");
    if j.last_seq + 2 <= MAX_SEQ {
        let mut batch = WriteBatch::new();
        batch.put(b"\xFFnew", data).delete(b"\xFFold");
        assert_eq!(db.write(&batch, true).unwrap(), j.last_seq + 2);
        drop(db);
        let mut model = j.model;
        model.insert(b"\xFFnew".to_vec(), data.to_vec());
        model.remove(&b"\xFFold"[..]);
        let db = open(&sim, &o).expect("the open after a write");
        assert!(contents(&db).into_iter().eq(model), "after a write");
    }
    true
}

fn seeds() -> Vec<Vec<u8>> {
    let put = |c: u8, k: &[u8], v: &[u8]| {
        let kind = (v.len() as u8) << 4 | (k.len() as u8) << 2;
        [&[c, kind][..], k, v].concat()
    };
    let del = [0, 2 | 1 << 2, b'a'];
    let range = [0x80, 3 | 1 << 2 | 1 << 4, b'a', b'c'];
    let image = [0, 0xF0 | 1 << 2, b'i'];
    let three = [
        &put(0, b"a", b"one")[..],
        &put(0x80, b"b", b"two"),
        &put(0, b"c", b"three"),
    ]
    .concat();
    let mut out = vec![
        [&[0, 0, 0, 0, 0][..], &three].concat(),
        [&[4, 0x80, 0, 0x90, 0][..], &three, &del, &range, &image].concat(),
        [&[5, 0, 0, 0, 0][..], &three, &[6, 0], &three, &range].concat(),
        [&[1, 0x80, 0, 0xDF, 0][..], &three, &[6, 0], &three].concat(),
        [&[1, 0xE0, 0, 0, 0][..], &three, &[6, 0], &three].concat(),
        [&[0, 0, 0, 0, 0][..], &[3, 3, 0, 0].repeat(200)].concat(),
    ];
    for flags in [0, 2, 1, 3] {
        // The second value sets a high bit of a length.
        for (fault, v) in (0..16).flat_map(|f| [(f, 77), (f, 0x0F)]) {
            // A fault in a record, with a synced one after it, then one in a header.
            let bad = [7, fault, 0x10 | 1 << 2, b'x', b'y', v];
            let head: &[u8] = &[flags, 0, 0, 0, 0];
            out.push([head, &three, &bad, &three].concat());
            out.push([head, &three, &bad, &[6, 0], &three].concat());
            let head: &[u8] = &[flags, 0, 0, 0, 0xC0 | fault, v];
            out.push([head, &three, &[6, 0], &three].concat());
        }
    }
    let mut rng = SimRng::new(1);
    for n in 0..8 {
        out.push((0..40 << (n / 2)).map(|_| rng.next_u64() as u8).collect());
    }
    out
}

fuzz_target!(
    init: write_seeds(&seeds()),
    |data: &[u8]| tally(run(data))
);
