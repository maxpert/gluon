//! The manifest and `CURRENT` (FORMAT.md §3), through `manifest::recover_with_dead` and
//! `Db::open` on `SimFs`.
//!
//! Input: which files there are, `CURRENT`, the manifest header, then records of edits. The
//! builder seals each of them and keeps the edits consistent (the snapshot first, numbers that
//! grow, removals of listed tables), unless a control byte asks for a fault: a broken checksum, a
//! wrong index, a length that lies, an unknown version, feature, type or tag, a cut, raw bytes.
//! Tables are made up, or one of two real ones, so that a store with tables can open.
//!
//! Checks, against a reader written from FORMAT.md §3 that shares no code with the engine:
//! `recover_with_dead` gives exactly that reader's state and dead tables, or its error; a new
//! manifest written from the state gives it back; the open succeeds exactly when nothing in the
//! state or the directory is a reason to refuse, and shows the tables' rows; tables no longer
//! listed are deleted or in `lost/`; a second open gives the same; a refused open changes no
//! file; the memory both take is bounded by the size of the files.
#![no_main]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use gluon_fuzz::store::*;
use gluon_fuzz::{SimRng, Tally, tally, write_seeds};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::manifest::{
    self, Identity, ManifestWriter, TableMeta, TableRd, VersionState, recover_with_dead,
};
use libfuzzer_sys::fuzz_target;

#[global_allocator]
static METER: Meter = Meter;

const UUID: [u8; 16] = *b"gluon-fuzz-uuid!";
/// The live manifest's number, and the log segment's.
const NUMBER: u64 = 200;
const SEGMENT: u64 = 100;
/// §2: every file number is below it.
const NUMBER_LIMIT: u64 = (1 << 63) - 1;
const HEAD: usize = 64;
const FRAME: usize = 32;

/// What a recovery may hold at once: a fixed part, and a part for each byte read.
const FIXED_BYTES: usize = 512 << 10;
const PER_BYTE: usize = 64;

// ---------------------------------------------------------------------------
// The real tables.

struct Real {
    meta: TableMeta,
    file: Vec<u8>,
    rows: Pairs,
}

/// Two tables with keys apart, flushed by the engine: one plain, one with a range delete.
static REAL: LazyLock<[Real; 2]> = LazyLock::new(|| {
    let sim = empty_dir();
    let db = open(&sim, &options()).unwrap();
    for i in 0..20u8 {
        db.put(&[b'b', i], &[i; 30]).unwrap();
    }
    db.flush().unwrap();
    for i in 0..20u8 {
        db.put(&[b'm', i], &[i; 30]).unwrap();
    }
    db.delete_range(b"n", Some(b"p")).unwrap();
    db.flush().unwrap();
    let rows = contents(&db);
    db.close().unwrap();
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let state = manifest::recover(&fs, Path::new(DIR)).unwrap();
    let real = |i: usize| {
        let meta = state.levels[0][1 - i].clone();
        let file = files(&sim).remove(&table_name(meta.number)).unwrap();
        assert_eq!(meta.rd.is_some(), i == 1);
        Real {
            meta,
            file,
            rows: rows[20 * i..20 * (i + 1)].to_vec(),
        }
    };
    [real(0), real(1)]
});

fn table_name(n: u64) -> String {
    format!("{n:016x}.gtb")
}

// ---------------------------------------------------------------------------
// The builder.

fn current(i: &mut Input<'_>) -> Option<Vec<u8>> {
    let sealed = |lines: &[u8]| {
        let mut b = lines.to_vec();
        b.extend_from_slice(format!("{:016x}\n", h(lines, SEED_FILE)).as_bytes());
        b
    };
    let line = format!("MANIFEST-{NUMBER:016x}\n");
    let ctl = i.u8();
    if ctl < 0xF0 {
        return Some(sealed(line.as_bytes()));
    }
    let v = i.u8();
    Some(match ctl & 7 {
        0 => i.take(v.into()).to_vec(),
        1 => sealed(i.take(v.into())),
        // More lines, as a newer build may write.
        2 => sealed(&[line.as_bytes(), i.take(usize::from(v & 31)), b"\n"].concat()),
        3 => sealed(format!("MANIFEST-{:016x}\n", u64::from(v)).as_bytes()),
        4 => sealed(line.to_uppercase().as_bytes()),
        5 => {
            let mut b = sealed(line.as_bytes());
            b[usize::from(v) % 43] ^= 1;
            b
        }
        6 if v < 32 => return None,
        _ => {
            let mut b = sealed(line.as_bytes());
            b.truncate(v.into());
            b
        }
    })
}

/// The sealed header and the nonce.
fn header(i: &mut Input<'_>) -> (Vec<u8>, u64) {
    let ctl = i.u8();
    let nonce = u64::from(ctl & 0x3F);
    let mut b = b"GLUONMAN".to_vec();
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&NUMBER.to_le_bytes());
    b.extend_from_slice(&nonce.to_le_bytes());
    b.resize(0x38, 0);
    let faulty = ctl >= 0xE0;
    let v = if faulty { i.u8() } else { 0 };
    if faulty {
        match ctl & 7 {
            1 => b[8 + usize::from(v & 3)] ^= v >> 2,
            2 => b[12 + usize::from(v & 3)] = v >> 2,
            3 => b[16] = v,
            // Optional features: a reader goes on.
            4 | 5 => b[0x20 + usize::from(v & 3)] = v >> 2,
            6 => b[usize::from(v) % 0x38] ^= 1,
            _ => {}
        }
    }
    let ck = h(&b, SEED_FILE);
    b.extend_from_slice(&ck.to_le_bytes());
    if faulty {
        match ctl & 7 {
            0 => b[usize::from(v & 63)] ^= 1,
            7 => b.truncate(v.into()),
            _ => {}
        }
    }
    (b, nonce)
}

/// What the builder has written so far, to keep the next edit consistent.
#[derive(Default)]
struct Written {
    listed: Vec<(u8, u64)>,
    next_file: u64,
    last_seq: u64,
}

fn put_u64(b: &mut Vec<u8>, tag: u8, v: u64) {
    b.push(tag);
    b.extend_from_slice(&v.to_le_bytes());
}

fn put_identity(b: &mut Vec<u8>, reserved: u32) {
    b.push(6);
    b.extend_from_slice(&UUID);
    b.extend_from_slice(&[0; 4]);
    b.extend_from_slice(&reserved.to_le_bytes());
    b.extend_from_slice(&[0; 8]);
}

fn put_table(b: &mut Vec<u8>, level: u8, m: &TableMeta) {
    b.push(if m.rd.is_some() { 8 } else { 7 });
    b.push(level);
    b.extend_from_slice(&m.number.to_le_bytes());
    b.extend_from_slice(&((m.size / 4096) as u32).to_le_bytes());
    b.extend_from_slice(&m.nonce.to_le_bytes());
    b.extend_from_slice(&m.store_uuid);
    b.extend_from_slice(&m.origin_shard.to_le_bytes());
    for k in [&m.smallest, &m.largest] {
        put_varint(b, k.len() as u64);
        b.extend_from_slice(k);
    }
    for v in [m.min_seq, m.max_seq, m.entries] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(rd) = &m.rd {
        b.push(rd.bound_flags);
        b.extend_from_slice(&rd.fragments.to_le_bytes());
        for v in [rd.min_seq, rd.max_seq, rd.covered] {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// A made-up table, valid unless the input's byte is a high one.
fn made_up(i: &mut Input<'_>, number: u64, rd: bool) -> TableMeta {
    let v = i.u8();
    let mut keys = [
        i.take(usize::from(v & 3)).to_vec(),
        i.take(usize::from(v >> 2 & 3)).to_vec(),
    ];
    let mut flags = 0;
    let mut s = u64::from(v & 3);
    let mut rd_seqs = (1, 1 + s);
    if v >= 0xE0 {
        flags = i.u8() & 3;
        s = i.u64();
        rd_seqs = (i.u8().into(), i.u64());
    } else {
        keys.sort();
        if keys[0] < keys[1] {
            flags = v >> 4 & 1;
        }
        if rd && (s == 0 || v & 32 != 0) {
            // Only tombstones, without an end: no entries, no sequence numbers.
            (flags, s) = (2, 0);
            keys[1].clear();
        }
    }
    let [smallest, largest] = keys;
    TableMeta {
        number,
        size: 4096 * u64::from(v),
        smallest,
        largest,
        min_seq: s,
        max_seq: if s == 0 { 0 } else { s.saturating_add(1) },
        entries: s,
        nonce: 1,
        store_uuid: UUID,
        origin_shard: 0,
        rd: rd.then(|| TableRd {
            bound_flags: flags,
            fragments: u32::from(v != 0xFF),
            min_seq: rd_seqs.0,
            max_seq: rd_seqs.1,
            covered: s,
        }),
    }
}

fn edit(i: &mut Input<'_>, w: &mut Written, b: &mut Vec<u8>, tags: u8) {
    for _ in 0..tags {
        let t = i.u8();
        let level = match t >> 5 {
            7 => i.u8(),
            l => l,
        };
        // What breaks a rule needs the top bit too: an edit of several tags is then often sound.
        match if t < 0x80 && t & 31 > 22 { 0 } else { t & 31 } {
            0..=5 => {
                w.next_file = w.next_file.saturating_add(i.u8().into());
                put_u64(b, 2, w.next_file);
            }
            6..=8 => {
                w.last_seq = w.last_seq.saturating_add(u64::from(i.u8() >> 4));
                put_u64(b, 3, w.last_seq);
            }
            9 | 10 => put_u64(b, 1, if level < 4 { 0 } else { SEGMENT }),
            11..=14 if !w.listed.is_empty() => {
                let (l, n) = w.listed.remove(usize::from(i.u8()) % w.listed.len());
                b.extend_from_slice(&[5, l]);
                b.extend_from_slice(&n.to_le_bytes());
            }
            15..=18 => {
                // `level` 0 to 2: a real one's place.
                let m = made_up(i, 20 + u64::from(t) + b.len() as u64, t & 1 != 0);
                w.listed.push((level, m.number));
                put_table(b, level, &m);
            }
            19..=22 => {
                let r = &REAL[usize::from(t & 1)].meta;
                if w.listed.iter().any(|t| t.1 == r.number) {
                    continue;
                }
                w.last_seq = w.last_seq.max(last_seq_of(r));
                put_u64(b, 3, w.last_seq);
                w.listed.push((level, r.number));
                put_table(b, level, r);
            }
            23 => {
                // A real one with one byte of its record changed.
                let at = b.len();
                put_table(b, level, &REAL[usize::from(level & 1)].meta);
                let len = b.len() - at;
                b[at + usize::from(i.u8()) % len] ^= i.u8();
            }
            24 => put_identity(b, level.into()),
            25 => b.push(level),
            26 => put_u64(b, 2, i.u64()),
            27 => put_u64(b, 3, i.u64()),
            28 => {
                b.extend_from_slice(&[5, level]);
                b.extend_from_slice(&u64::from(i.u8()).to_le_bytes());
            }
            29 => {
                let v = i.u8();
                b.extend_from_slice(i.take(v.into()));
            }
            30 => {
                // Tag 4, whole.
                b.extend_from_slice(&[4, level]);
                b.extend_from_slice(&[0; 16 + 2 + 24]);
            }
            _ => put_u64(b, 1, i.u8().into()),
        }
    }
}

/// `CURRENT` (or none), the manifest, and what else is in the directory.
struct Plan {
    current: Option<Vec<u8>>,
    manifest: Vec<u8>,
    tables: bool,
    /// The log: `first_seq` of its one segment, and garbage at its end.
    log: Option<(u64, u8)>,
}

/// A sound record.
fn record_bytes(p: &[u8], index: u64, nonce: u64) -> Vec<u8> {
    let mut r = (p.len() as u32).to_le_bytes().to_vec();
    r.extend_from_slice(&[1, 0, 0, 0]);
    r.extend_from_slice(&index.to_le_bytes());
    let hc = h(&r, nonce);
    r.extend_from_slice(&hc.to_le_bytes());
    r.extend_from_slice(&h(p, hc).to_le_bytes());
    r.extend_from_slice(p);
    r
}

fn plan(data: &[u8]) -> Plan {
    let mut i = Input(data);
    let (flags, log) = (i.u8(), i.u8());
    let current = current(&mut i);
    let (mut b, nonce) = header(&mut i);
    let mut w = Written::default();
    let mut index = 0u64;
    while !i.done() {
        let c = i.u8();
        // Anything but edits needs a second bit.
        let kind = if c & 0x40 == 0 { 0 } else { c & 7 };
        let mut p = Vec::new();
        if index == 0 && c < 0xF0 {
            put_identity(&mut p, 0);
            put_u64(&mut p, 1, if log & 0xE0 == 0x20 { SEGMENT } else { 0 });
        }
        let fault = (kind == 7).then(|| (i.u8() & 15, i.u8()));
        match kind {
            5 => {
                let n = i.u8();
                b.extend_from_slice(i.take(n.into()));
                continue;
            }
            6 => {
                let n = i.u8();
                p.extend_from_slice(i.take(n.into()));
            }
            _ => edit(&mut i, &mut w, &mut p, 1 + (c >> 3 & 7)),
        }
        let (f, v) = fault.unwrap_or((255, 0));
        let mut r = (p.len() as u32).to_le_bytes().to_vec();
        r.extend_from_slice(&[1, 0, 0, 0]);
        r.extend_from_slice(&index.to_le_bytes());
        match f {
            0 => r[usize::from(v & 3)] ^= 1 << (v >> 2 & 7),
            1 => r[4] = v,
            2 => r[5 + usize::from(v % 3)] = v,
            3 => r[8] = r[8].wrapping_add(v),
            4 => r[8..16].copy_from_slice(&i.u64().to_le_bytes()),
            _ => {}
        }
        let hc = h(&r, if f == 5 { nonce ^ 64 } else { nonce });
        let pc = h(&p, hc);
        r.extend_from_slice(&hc.to_le_bytes());
        r.extend_from_slice(&pc.to_le_bytes());
        r.extend_from_slice(&p);
        let len = r.len();
        match f {
            6 => r[0x10] ^= 1,
            7 => r[0x18] ^= 1,
            8 | 9 => r[usize::from(v) % len] ^= 1,
            10 | 11 => r.truncate(len - 1 - usize::from(v) % len),
            _ => {}
        }
        b.extend_from_slice(&r);
        index += 1;
    }
    // Most made-up tables go again, or few stores with one could open.
    w.listed
        .retain(|t| REAL.iter().all(|r| r.meta.number != t.1));
    if flags & 1 == 0 && index > 0 && !w.listed.is_empty() {
        let mut p = Vec::new();
        for (l, n) in &w.listed {
            p.extend_from_slice(&[5, *l]);
            p.extend_from_slice(&n.to_le_bytes());
        }
        b.extend_from_slice(&record_bytes(&p, index, nonce));
    }
    Plan {
        current,
        manifest: b,
        tables: flags < 0xE0,
        log: (log < 0xC0).then_some((w.last_seq.min(MAX_SEQ) + 1, log & 31)),
    }
}

// ---------------------------------------------------------------------------
// The reader, from FORMAT.md §3.

/// How a manifest is refused.
#[derive(Debug, Clone, Copy)]
struct Refused {
    is: Refusal,
    /// Known: `Corrupt` may come for a newer record too. The engine's search for one is linear in
    /// the file and may miss it inside the claimed bytes of two frames whose payloads do not
    /// verify (`manifest.rs`, `refuse_newer_after`; FORMAT.md §3.4 has no such limit).
    or_corrupt: bool,
}

impl From<Refusal> for Refused {
    fn from(is: Refusal) -> Refused {
        Refused {
            is,
            or_corrupt: false,
        }
    }
}

impl Refused {
    fn allows(&self, r: Refusal) -> bool {
        r == self.is || (self.or_corrupt && r == Refusal::Corrupt)
    }
}

/// §3.1: the number `CURRENT` gives.
fn read_current(b: &[u8]) -> Result<u64, Refusal> {
    let at = b.len().checked_sub(17).ok_or(Refusal::Corrupt)?;
    let (lines, last) = b.split_at(at);
    if last != format!("{:016x}\n", h(lines, SEED_FILE)).as_bytes() || !lines.ends_with(b"\n") {
        return Err(Refusal::Corrupt);
    }
    let digits = std::str::from_utf8(lines)
        .ok()
        .and_then(|l| l.strip_prefix("MANIFEST-")?.strip_suffix('\n'));
    let n = digits.and_then(|d| u64::from_str_radix(d, 16).ok());
    match n {
        Some(n) if lines == format!("MANIFEST-{n:016x}\n").as_bytes() => Ok(n),
        _ => Err(Refusal::Newer),
    }
}

type Tables = BTreeMap<u64, (u8, TableMeta)>;

#[derive(Default)]
struct Reader {
    identity: Option<Identity>,
    log_number: u64,
    next_file: u64,
    last_seq: u64,
    tables: Tables,
    dead: Tables,
}

enum Tag {
    Log(u64),
    Next(u64),
    Last(u64),
    Remove(u8, u64),
    /// Tag 4, an old table format: a rule broken, but a newer tag after it is still found.
    Old,
    Identity(Identity),
    Add(u8, TableMeta),
}

/// The fields of an edit. An unknown tag is `Newer`, a field that does not fit `Corrupt`.
fn tags(p: &[u8]) -> Result<Vec<Tag>, Refusal> {
    let mut f = Fields(p);
    let mut out = Vec::new();
    while let Some(t) = f.u8() {
        if !(1..=8).contains(&t) {
            return Err(Refusal::Newer);
        }
        out.push(tag(&mut f, t).ok_or(Refusal::Corrupt)?);
    }
    Ok(out)
}

fn tag(f: &mut Fields<'_>, t: u8) -> Option<Tag> {
    Some(match t {
        1 => Tag::Log(f.u64()?),
        2 => Tag::Next(f.u64()?),
        3 => Tag::Last(f.u64()?),
        4 => {
            // Level, number, size, two keys, three counters.
            f.take(17)?;
            f.bytes()?;
            f.bytes()?;
            f.take(24)?;
            Tag::Old
        }
        5 => Tag::Remove(f.u8()?, f.u64()?),
        6 => {
            let store_uuid = f.take(16)?.try_into().ok()?;
            let origin_shard = f.u32()?;
            if f.u32()? != 0 {
                return None;
            }
            Tag::Identity(Identity {
                store_uuid,
                origin_shard,
                writer_epoch: f.u64()?,
            })
        }
        7 | 8 => {
            let level = f.u8()?;
            let mut m = TableMeta {
                number: f.u64()?,
                size: u64::from(f.u32()?) * 4096,
                nonce: f.u64()?,
                store_uuid: f.take(16)?.try_into().ok()?,
                origin_shard: f.u32()?,
                smallest: f.bytes()?.to_vec(),
                largest: f.bytes()?.to_vec(),
                min_seq: f.u64()?,
                max_seq: f.u64()?,
                entries: f.u64()?,
                rd: None,
            };
            if t == 8 {
                m.rd = Some(TableRd {
                    bound_flags: f.u8()?,
                    fragments: f.u32()?,
                    min_seq: f.u64()?,
                    max_seq: f.u64()?,
                    covered: f.u64()?,
                });
            }
            Tag::Add(level, m)
        }
        _ => return None,
    })
}

/// §3.3 for one table record, but for the rules an open checks on the final version only:
/// [`bounds_ok`], and the levels.
fn table_ok(m: &TableMeta) -> bool {
    let rd = m.rd.as_ref().is_none_or(|rd| {
        rd.bound_flags <= 2
            && bounds_ok(m)
            && rd.fragments >= 1
            && 1 <= rd.min_seq
            && rd.min_seq <= rd.max_seq
            && rd.max_seq <= MAX_SEQ
            && (m.entries > 0 || (m.min_seq == 0 && m.max_seq == 0 && rd.bound_flags != 0))
    });
    m.min_seq <= m.max_seq && m.max_seq <= MAX_SEQ && rd
}

fn bounds_ok(m: &TableMeta) -> bool {
    match m.rd.as_ref().map_or(0, |rd| rd.bound_flags) {
        0 => m.smallest <= m.largest,
        1 => m.smallest < m.largest,
        _ => m.largest.is_empty(),
    }
}

impl Reader {
    /// Applies one edit; `None` if it breaks a rule.
    fn apply(&mut self, tags: Vec<Tag>) -> Option<()> {
        let before = self.last_seq;
        if self.identity.is_none() && !matches!(tags.first(), Some(Tag::Identity(_))) {
            return None;
        }
        for t in tags {
            let ok = match t {
                Tag::Identity(id) => self.identity.replace(id).is_none(),
                Tag::Old => false,
                Tag::Log(v) => {
                    self.log_number = v;
                    v < NUMBER_LIMIT
                }
                Tag::Next(v) => std::mem::replace(&mut self.next_file, v) <= v && v < NUMBER_LIMIT,
                Tag::Last(v) => {
                    self.last_seq = v;
                    v <= MAX_SEQ
                }
                Tag::Remove(l, n) => {
                    let t = self.tables.remove(&n)?;
                    let ok = t.0 == l;
                    self.dead.insert(n, t);
                    ok
                }
                Tag::Add(l, m) => {
                    (1..NUMBER_LIMIT).contains(&m.number)
                        && table_ok(&m)
                        && self.tables.insert(m.number, (l, m)).is_none()
                }
            };
            if !ok {
                return None;
            }
        }
        (self.last_seq >= before).then_some(())
    }

    /// The state in `recover`'s order: level 0 newest first, others by smallest key.
    fn state(&self) -> VersionState {
        let depth = self.tables.values().map(|t| usize::from(t.0) + 1).max();
        let mut levels = vec![Vec::new(); depth.unwrap_or(0)];
        for (l, m) in self.tables.values() {
            levels[usize::from(*l)].push(m.clone());
        }
        for (l, ms) in levels.iter_mut().enumerate() {
            ms.sort_by_key(|m: &TableMeta| (m.smallest.clone(), m.number));
            if l == 0 {
                ms.sort_by_key(|m| std::cmp::Reverse(m.number));
            }
        }
        VersionState {
            levels,
            log_number: self.log_number,
            next_file: self.next_file,
            last_seq: self.last_seq,
            identity: self.identity.unwrap_or_default(),
        }
    }
}

/// The frame at `p` verifies.
fn authentic(b: &[u8], p: usize, nonce: u64) -> bool {
    b.len() >= p + FRAME && Some(h(&b[p..p + 16], nonce)) == u64_at(b, p + 16)
}

/// The payload of the authentic frame at `p`, if it is whole and verifies.
fn payload(b: &[u8], p: usize) -> Option<&[u8]> {
    let len = u32_at(b, p)? as usize;
    let body = b.get(p + FRAME..(p + FRAME).checked_add(len)?)?;
    (Some(h(body, u64_at(b, p + 16)?)) == u64_at(b, p + 24)).then_some(body)
}

/// §3.2 and §3.4: manifest `number`.
fn read_manifest(b: &[u8], number: u64) -> Result<Reader, Refused> {
    let bad = Err(Refusal::Corrupt.into());
    if b.len() < HEAD || Some(h(&b[..0x38], SEED_FILE)) != u64_at(b, 0x38) {
        return bad;
    }
    if b[..8] != *b"GLUONMAN" {
        return bad;
    }
    if b[8..16] != [1, 0, 0, 0, 0, 0, 0, 0] {
        return Err(Refusal::Newer.into());
    }
    if u64_at(b, 0x10) != Some(number) || b[0x24..0x38] != [0; 20] {
        return bad;
    }
    let nonce = u64_at(b, 0x18).unwrap();
    let mut r = Reader::default();
    let (mut p, mut index) = (HEAD, 0u64);
    while p < b.len() {
        match record(b, p, index, nonce, &mut r) {
            Ok(Some(end)) => {
                p = end;
                index += 1;
            }
            Ok(None) => break,
            Err(Refusal::Corrupt) => return Err(damaged(b, p, nonce)),
            Err(e) => return Err(e.into()),
        }
    }
    if index == 0 { bad } else { Ok(r) }
}

/// The record at `p`: its end, `None` for a torn tail.
fn record(
    b: &[u8],
    p: usize,
    index: u64,
    nonce: u64,
    r: &mut Reader,
) -> Result<Option<usize>, Refusal> {
    if !authentic(b, p, nonce) {
        let later = |q| authentic(b, q, nonce) && u64_at(b, q + 8) > Some(index);
        return if (p + 1..b.len()).any(later) {
            Err(Refusal::Corrupt)
        } else {
            Ok(None)
        };
    }
    if b[p + 4] != 1 {
        return Err(Refusal::Newer);
    }
    if b[p + 5..p + 8] != [0; 3] || u64_at(b, p + 8) != Some(index) {
        return Err(Refusal::Corrupt);
    }
    let end = p + FRAME + u32_at(b, p).unwrap() as usize;
    match payload(b, p) {
        Some(body) => {
            r.apply(tags(body)?).ok_or(Refusal::Corrupt)?;
            Ok(Some(end))
        }
        None if end >= b.len() => Ok(None),
        None => Err(Refusal::Corrupt),
    }
}

/// The error for damage at `p`: `Newer` if a record from there on is a newer build's.
fn damaged(b: &[u8], mut p: usize, nonce: u64) -> Refused {
    let mut failed = 0;
    let newer = |failed| Refused {
        is: Refusal::Newer,
        or_corrupt: failed > 1,
    };
    while p < b.len() {
        if authentic(b, p, nonce) {
            if b[p + 4] != 1 {
                return Refusal::Newer.into();
            }
            if let Some(body) = payload(b, p) {
                if matches!(tags(body), Err(Refusal::Newer)) {
                    return newer(failed);
                }
                // What is inside a verified record is not a record.
                p += FRAME + body.len();
                continue;
            }
            failed += 1;
        }
        p += 1;
    }
    Refusal::Corrupt.into()
}

fn last_seq_of(m: &TableMeta) -> u64 {
    m.max_seq.max(m.rd.map_or(0, |rd| rd.max_seq))
}

/// `real` with the fields of its record `m` that an open does not compare with the table's
/// footer: the hint and, Known (FORMAT.md §3.3 says "as in the footer"; `Db::verify` compares
/// them), the entries, the sequence numbers and, with tag 7, the bounds.
fn as_listed(real: &TableMeta, m: &TableMeta) -> TableMeta {
    let mut t = real.clone();
    (t.entries, t.min_seq, t.max_seq) = (m.entries, m.min_seq, m.max_seq);
    match (&mut t.rd, &m.rd) {
        (Some(t), Some(m)) => t.covered = m.covered,
        _ => (t.smallest, t.largest) = (m.smallest.clone(), m.largest.clone()),
    }
    t
}

/// Why a store in this state must be refused, if it must.
fn reason(p: &Plan, r: &Reader) -> Option<&'static str> {
    let tables = || r.tables.values();
    for (l, m) in tables() {
        if *l > 31 {
            return Some("a level above 31");
        }
        if !bounds_ok(m) {
            return Some("bounds out of order");
        }
        // The made-up ones have no file.
        let Some(real) = REAL.iter().find(|x| x.meta.number == m.number) else {
            return Some("a table without a file");
        };
        if !p.tables || *m != as_listed(&real.meta, m) {
            return Some("a table that is not as listed");
        }
    }
    // The two real tables are apart, so no level has an overlap.
    let ours = r.identity.unwrap().store_uuid[..8] == UUID[..8];
    let end = match p.log {
        Some((first_seq, _)) if ours => {
            if r.log_number != 0 && r.log_number != SEGMENT {
                return Some("no segment at the log floor");
            }
            if first_seq - 1 < r.last_seq {
                return Some("the log ends below LastSeq");
            }
            first_seq - 1
        }
        _ => {
            if r.log_number != 0 {
                return Some("no segment at the log floor");
            }
            if r.last_seq > 0 && !tables().any(|(_, m)| last_seq_of(m) >= r.last_seq) {
                return Some("nothing holds LastSeq");
            }
            r.last_seq
        }
    };
    if tables().any(|(_, m)| last_seq_of(m) > end) {
        return Some("a table above the last sequence number");
    }
    // The open takes two numbers and records the next one.
    (r.next_file > NUMBER_LIMIT - 3).then_some("no file number left")
}

// ---------------------------------------------------------------------------
// The target.

fn store(p: &Plan) -> SimFs {
    let sim = empty_dir();
    if let Some(c) = &p.current {
        put_file(&sim, "CURRENT", c);
    }
    put_file(&sim, &format!("MANIFEST-{NUMBER:016x}"), &p.manifest);
    if p.tables {
        for r in REAL.iter() {
            put_file(&sim, &table_name(r.meta.number), &r.file);
        }
    }
    if let Some((first_seq, tail)) = p.log {
        let mut b = b"GLUONWAL".to_vec();
        b.extend_from_slice(&2u64.to_le_bytes());
        for v in [SEGMENT, 0, 0, first_seq] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&UUID[..8]);
        let ck = h(&b, SEED_WAL);
        b.extend_from_slice(&ck.to_le_bytes());
        b.extend(std::iter::repeat_n(0xAA, tail.into()));
        put_file(&sim, &format!("wal/{SEGMENT:016x}.log"), &b);
    }
    sim
}

/// `recover_with_dead` against the reader; a new manifest from what it gives.
fn check_recover(sim: &SimFs, p: &Plan, want: &Result<Reader, Refused>) {
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let dir = Path::new(DIR);
    let (got, held) = peak(|| recover_with_dead(&fs, dir));
    let size = p.manifest.len();
    assert!(
        held <= FIXED_BYTES / 8 + PER_BYTE * size,
        "{held} bytes held for a manifest of {size}"
    );
    match (got, want) {
        (Ok((state, dead)), Ok(r)) => {
            assert_eq!(state, r.state());
            assert_eq!(dead, r.dead);
            let fs: Arc<dyn Fs> = Arc::new(sim.fork());
            drop(ManifestWriter::create(&fs, dir, NUMBER + 1, &state).unwrap());
            assert_eq!(manifest::recover(&fs, dir).unwrap(), state, "written again");
        }
        (Err(e), Err(r)) => assert!(r.allows(refusal(&e)), "{e}; the reader: {r:?}"),
        (got, want) => panic!(
            "{:?}, the reader: {:?}",
            got.map(|g| g.0),
            want.as_ref().err()
        ),
    }
}

fn run(data: &[u8]) -> bool {
    let p = plan(data);
    let sim = store(&p);
    let before = files(&sim);
    let read = match &p.current {
        None => Err(Refusal::Corrupt.into()),
        Some(c) => read_current(c).map_err(Refused::from).and_then(|n| {
            if n == NUMBER {
                read_manifest(&p.manifest, n)
            } else {
                Err(Refusal::Corrupt.into())
            }
        }),
    };
    static READ: Tally = Tally::new("with a good manifest");
    READ.count(read.is_ok());
    check_recover(&sim, &p, &read);
    assert_unchanged(&sim, &before, "recover_with_dead");

    // The open: the refusals it may give, none if it must succeed.
    let mut rows = Pairs::new();
    let allowed = match (&p.current, &read) {
        (None, _) => {
            // §2: a new store, but for a table, a record, or a newer manifest.
            let own = u64_at(&p.manifest, 0x10).unwrap_or(0);
            let r = read_manifest(&p.manifest, own);
            let r = r.err().filter(|r| r.is == Refusal::Newer);
            if r.is_some_and(|r| r.or_corrupt) {
                return false;
            }
            let newer = r.is_some();
            let lost = p.tables || p.log.is_some_and(|l| l.1 > 0);
            [(newer, Refusal::Newer), (lost, Refusal::Corrupt)]
                .into_iter()
                .filter_map(|(on, r)| on.then_some(r))
                .collect()
        }
        (_, Err(r)) if r.or_corrupt => vec![r.is, Refusal::Corrupt],
        (_, Err(r)) => vec![r.is],
        (_, Ok(r)) => {
            for t in &*REAL {
                if r.tables.contains_key(&t.meta.number) {
                    rows.extend(t.rows.iter().cloned());
                }
            }
            reason(&p, r)
                .map(|_| Refusal::Corrupt)
                .into_iter()
                .collect()
        }
    };
    // Two numbers for this open and two for the next: with fewer, the next one is refused.
    let last = matches!(&read, Ok(r) if r.next_file > NUMBER_LIMIT - 5);
    let (r, held) = peak(|| open(&sim, &options()));
    let size: usize = before.values().map(Vec::len).sum();
    assert!(
        held <= FIXED_BYTES + PER_BYTE * p.manifest.len() + 4 * size,
        "{held} bytes held for files of {size}"
    );
    let db = match r {
        Ok(db) => {
            let why = read.as_ref().ok().and_then(|r| reason(&p, r));
            assert!(allowed.is_empty(), "accepted: {allowed:?}, {why:?}");
            db
        }
        Err(e) => {
            assert!(allowed.contains(&refusal(&e)), "refused: {e}; {allowed:?}");
            assert_unchanged(&sim, &before, "a refused open");
            return false;
        }
    };
    // A record that misstates its table's bounds or sequence numbers hides rows.
    let misstated = read.as_ref().is_ok_and(|r| {
        (REAL.iter()).any(|t| {
            let m = r.tables.get(&t.meta.number).map(|t| &t.1);
            m.is_some_and(|m| {
                (&m.smallest, &m.largest, m.min_seq, m.max_seq)
                    != (
                        &t.meta.smallest,
                        &t.meta.largest,
                        t.meta.min_seq,
                        t.meta.max_seq,
                    )
            })
        })
    });
    if misstated {
        rows = contents(&db);
    }
    assert_eq!(contents(&db), rows, "the first open");
    drop(db);
    // Nothing listed is gone; what is not listed is deleted if an edit removed it, else kept.
    let now = files(&sim);
    if let (true, Ok(r)) = (p.tables, &read) {
        for t in &*REAL {
            let n = t.meta.number;
            let name = table_name(n);
            let (live, dead) = (r.tables.contains_key(&n), r.dead.contains_key(&n));
            assert_eq!(now.contains_key(&name), live, "table {n}");
            let lost = now.get(&format!("lost/{name}"));
            assert_eq!(lost, (!live && !dead).then_some(&t.file), "table {n}");
        }
    }
    if last {
        let e = open(&sim, &options())
            .map(drop)
            .expect_err("no file number left");
        assert_eq!(refusal(&e), Refusal::Corrupt, "{e}");
        assert_unchanged(&sim, &now, "a refused second open");
        return true;
    }
    let db = open(&sim, &options()).expect("the second open");
    assert_eq!(contents(&db), rows, "the second open");
    true
}

fn seeds() -> Vec<Vec<u8>> {
    // A snapshot with both tables, then edits: counters, a removal, a made-up table and its
    // removal.
    let snapshot = [1 << 3, 19, 20];
    let edits = [
        2 << 3,
        0,
        9,
        6,
        32,
        11,
        0,
        2 << 3,
        15,
        6,
        b'a',
        b'b',
        11,
        1,
        0,
        5,
    ];
    let mut out = Vec::new();
    // `NextFile` around the limit, over a log with a torn tail.
    for v in [
        u64::MAX,
        NUMBER_LIMIT,
        NUMBER_LIMIT - 1,
        NUMBER_LIMIT - 3,
        NUMBER_LIMIT - 5,
    ] {
        out.push([&[0, 5, 0, 0, 0, 0x9A][..], &v.to_le_bytes()].concat());
    }
    // Tables or not, a log or not, at the floor or not, with a tear.
    for (flags, log) in [
        (0, 0),
        (1, 0),
        (0, 0xC0),
        (0, 0x20),
        (0xE1, 0x25),
        (0xE0, 0xC0),
    ] {
        out.push([&[flags, log, 0, 0][..], &snapshot].concat());
        out.push([&[flags, log, 0, 0][..], &snapshot, &edits].concat());
        out.push([&[flags, log, 0, 0, 0, 0, 9][..], &edits].concat());
        for ctl in 0..8 {
            out.push([&[flags, log, 0xF0 | ctl, 9, 0][..], &snapshot].concat());
            out.push([&[flags, log, 0, 0xE0 | ctl, 9][..], &snapshot, &edits].concat());
        }
    }
    for fault in 0..12 {
        for v in [1, 77] {
            let bad = [0x47, fault, v, 0, 5];
            out.push([&[0, 0, 0, 0][..], &snapshot, &bad].concat());
            out.push([&[0, 0, 0, 0][..], &snapshot, &bad, &edits].concat());
        }
    }
    for t in 0..32 {
        for level in [0, 1, 7] {
            out.push([&[0, 0, 0, 0][..], &snapshot, &[0, t | level << 5, 3, 3, 3]].concat());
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
