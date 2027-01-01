//! A store on a file system that logs the reads of table files, and a model of
//! what it must answer.

#![allow(dead_code)]

#[path = "../frame_util/mod.rs"]
pub mod format;

use std::collections::BTreeMap;
use std::io;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::{Db, IterOptions, Options};

pub const PAGE: u64 = 4096;
pub const DIR: &str = "/db";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fault {
    Fail,
    Damage,
}

#[derive(Debug, Default)]
pub struct State {
    /// Pages of each read of a table file.
    log: Vec<Range<u64>>,
    /// Every read of this page of a table file fails or is damaged.
    fault: Option<(u64, Fault)>,
}

#[derive(Debug, Clone)]
pub struct TestFs {
    pub inner: SimFs,
    st: Arc<Mutex<State>>,
}

#[derive(Debug)]
struct TestFile {
    inner: Arc<dyn ReadableFile>,
    st: Option<Arc<Mutex<State>>>,
}

impl TestFile {
    /// Logs a read; the place in it of the damaged page, if it holds one.
    fn note(&self, offset: u64, len: usize) -> io::Result<Option<usize>> {
        let Some(st) = &self.st else { return Ok(None) };
        let mut st = st.lock().unwrap();
        let end = offset + len as u64;
        st.log.push(offset / PAGE..end.div_ceil(PAGE));
        match st.fault {
            Some((p, f)) if offset <= p * PAGE && (p + 1) * PAGE <= end => match f {
                Fault::Fail => Err(io::Error::other(format!("page {p} cannot be read"))),
                Fault::Damage => Ok(Some((p * PAGE - offset) as usize)),
            },
            _ => Ok(None),
        }
    }
}

impl ReadableFile for TestFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let bad = self.note(offset, buf.len())?;
        self.inner.read_exact_at(offset, buf)?;
        if let Some(at) = bad {
            buf[at + 100] ^= 0x40;
        }
        Ok(())
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let bad = self.note(offset, len)?;
        let mut b = self.inner.read_block(offset, len, spare)?;
        if let Some(at) = bad {
            b[at + 100] ^= 0x40;
        }
        Ok(b)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for TestFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let table = path.extension().is_some_and(|e| e == "gtb");
        Ok(Arc::new(TestFile {
            inner: self.inner.open(path)?,
            st: table.then(|| Arc::clone(&self.st)),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

/// The options of these tests: no read but those of the call under test, and
/// no compaction unless a test asks for one.
pub fn options(cache: u64) -> Options {
    let mut o = Options::default();
    o.block_cache_bytes = cache;
    o.entry_cache_share = 0;
    o.reserve_bytes = Some(0);
    o.adaptive_io = false;
    o.background = Background::Inline;
    o.l0_compaction_trigger = 100;
    o.l0_stop_trigger = 200;
    // A merge of that many tables has a large reserve.
    o.memory_budget = 512 << 20;
    o.sync_writes = false;
    o
}

pub struct Store {
    pub db: Db,
    pub fs: TestFs,
    pub opts: Options,
}

impl Store {
    pub fn with(opts: Options) -> Store {
        let fs = TestFs {
            inner: SimFs::new(),
            st: Arc::default(),
        };
        let db = Db::open(Arc::new(fs.clone()), Path::new(DIR), opts.clone()).unwrap();
        Store { db, fs, opts }
    }

    pub fn new(cache: u64) -> Store {
        Store::with(options(cache))
    }

    /// Flushes, and opens the store again: nothing is cached.
    pub fn settle(self) -> Store {
        self.db.flush().unwrap();
        let opts = self.opts.clone();
        self.reopen(opts)
    }

    pub fn reopen(self, opts: Options) -> Store {
        let Store { db, fs, .. } = self;
        db.close().unwrap();
        let db = Db::open(Arc::new(fs.clone()), Path::new(DIR), opts.clone()).unwrap();
        let s = Store { db, fs, opts };
        s.reads();
        s
    }

    /// The pages of each read of a table file since the last call.
    pub fn reads(&self) -> Vec<Range<u64>> {
        std::mem::take(&mut self.fs.st.lock().unwrap().log)
    }

    pub fn fault(&self, f: Option<(u64, Fault)>) {
        self.fs.st.lock().unwrap().fault = f;
    }

    pub fn decodes(&self) -> u64 {
        self.db.value_decodes()
    }
}

pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn key(i: u64) -> Vec<u8> {
    format!("key{i:012}").into_bytes()
}

/// `len` bytes; those of an odd `i` pack to about a third, the others do not
/// pack.
pub fn value(i: u64, len: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(len + 64);
    let mut n = i;
    while v.len() < len {
        n = mix(n.wrapping_add(0x9E37_79B9_7F4A_7C15));
        if i % 2 == 1 {
            let n = n >> 40;
            v.extend_from_slice(
                format!("{{\"user\":{n},\"state\":\"active\",\"city\":\"Karachi\"}},").as_bytes(),
            );
        } else {
            v.extend_from_slice(&n.to_le_bytes());
        }
    }
    v.truncate(len);
    v
}

/// Lengths on both sides of every limit: in a frame, behind it, of several
/// blocks, above what the cache keeps, above one read.
pub fn mixed_len(i: u64) -> usize {
    match mix(i) % 400 {
        0 => 1_300_000,
        1..4 => 70_000,
        4..8 => 65_536,
        8..16 => 20_000,
        16..56 => 5_000,
        56..60 => 4_096,
        60..68 => 0,
        r => 20 + 2 * r as usize,
    }
}

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;

/// Puts keys `2 * i` for each of `n`: odd numbers are absent keys.
pub fn fill(s: &Store, n: Range<u64>, len: impl Fn(u64) -> usize) -> Model {
    let mut m = Model::new();
    for i in n {
        let v = value(i, len(i));
        s.db.put(&key(2 * i), &v).unwrap();
        m.insert(key(2 * i), v);
    }
    m
}

/// `len` bytes of `v` from `at` on, as far as it goes.
pub fn cut(v: &[u8], at: usize, len: usize) -> &[u8] {
    let to = at.saturating_add(len).min(v.len());
    &v[at.min(to)..to]
}

pub fn pages(r: &[Range<u64>]) -> u64 {
    r.iter().map(|r| r.end - r.start).sum()
}

/// A frame as its bytes in the file say (`FORMAT.md`, 5.3).
#[derive(Debug, Clone)]
pub struct FrameInfo {
    pub page: u64,
    /// The number in the table of its first row, and its rows.
    pub first: u64,
    pub rows: u64,
    /// First row (in the frame) and whether it is packed, of each value block. The
    /// rows without bytes in front of the first one belong to it.
    pub blocks: Vec<(u64, bool)>,
    /// The pages of its end value, which is its last row; empty without one.
    pub value: Range<u64>,
    /// The page behind the frame and its end value.
    pub end: u64,
}

impl FrameInfo {
    /// The rows of the table whose values lie in block `b`.
    pub fn rows_of(&self, b: usize) -> Range<u64> {
        let to = match self.blocks.get(b + 1) {
            Some(b) => b.0,
            None => self.rows - u64::from(!self.value.is_empty()),
        };
        self.first + self.blocks[b].0..self.first + to
    }

    pub fn has(&self, row: u64) -> bool {
        (self.first..self.first + self.rows).contains(&row)
    }

    /// The row of its end value.
    pub fn end_row(&self) -> Option<u64> {
        (!self.value.is_empty()).then(|| self.first + self.rows - 1)
    }
}

/// The frames of the store's only table.
pub fn frames_of(s: &Store) -> Vec<FrameInfo> {
    let dir = Path::new(DIR);
    let names = s.fs.inner.list(dir).unwrap();
    let mut tables = names.iter().filter(|n| n.ends_with(".gtb"));
    let file = s.fs.inner.open(&dir.join(tables.next().unwrap())).unwrap();
    assert!(tables.next().is_none(), "more than one table");
    let mut b = vec![0; file.len() as usize];
    file.read_exact_at(0, &mut b).unwrap();
    frames_in(&b)
}

/// The frames of the table with bytes `b`. The note of the table says the lengths
/// of the pieces.
pub fn frames_in(b: &[u8]) -> Vec<FrameInfo> {
    const PAGE: usize = 4096;
    use format::{u16_at, u32_at, u64_at};
    let f = b.len() - PAGE;
    let (count, region) = (u32_at(b, f + 0x34), u32_at(b, f + 0x38) * PAGE);
    let mut note = format::note_of(b.as_chunks().0).into_iter().peekable();
    let (mut at, mut first, mut out) = (0, 0, Vec::new());
    while at < region {
        let page_end = (at / PAGE + 1) * PAGE;
        let (keys, raw) = (u16_at(b, at + 8), u16_at(b, at + 10) & 0x7FFF);
        let keys_at = at + 16;
        let unpacked = format::unpack(&b[keys_at..keys_at + keys], raw, &[]);
        let (rows, stored) = format::key_block(&unpacked);
        let value = note.next_if(|(no, _)| *no == out.len()).map(|n| n.1);
        // Rows without the end value.
        let inner = rows.len() - usize::from(value.is_some());
        let mut blocks: Vec<(u64, bool)> = Vec::new();
        for i in (0..inner).filter(|&i| stored[i] > 0) {
            let next = (i + 1..inner).find(|&j| stored[j] > 0).unwrap_or(inner);
            let raw: usize = rows[i..next].iter().map(|r| r.3).sum();
            let from = if blocks.is_empty() { 0 } else { i as u64 };
            blocks.push((from, stored[i] < raw));
        }
        let (mut end, mut pages) = (page_end, 0..0);
        if let Some(v) = value {
            let start = at / PAGE * PAGE + v.at;
            let mut pos = start;
            for len in &v.lens {
                pos += len + if pos + len > page_end { 8 } else { 0 };
            }
            let passes = pos > page_end;
            if v.raw > 16_384 {
                pos += 2 * v.lens.len() + 8;
            }
            end = pos.next_multiple_of(PAGE);
            // A frame starts with a checksum, and free room is 0.
            let next = pos.next_multiple_of(16);
            if passes && PAGE - next % PAGE >= 1_024 && next < region && u64_at(b, next) != 0 {
                end = next;
            }
            pages = (start / PAGE) as u64..end.div_ceil(PAGE) as u64;
        }
        out.push(FrameInfo {
            page: (at / PAGE) as u64,
            first,
            rows: rows.len() as u64,
            blocks,
            value: pages,
            end: end.div_ceil(PAGE) as u64,
        });
        first += rows.len() as u64;
        at = end;
    }
    assert_eq!((at, out.len()), (region, count), "the frames of the file");
    out
}

/// Walks a range with both bounds, forward and back, while the memtable that the
/// iterator reads is flushed and then all tables are merged. The rows are those of the
/// model. Both bounds may lie among rows that only the memtable has: there no other
/// source ends the walk.
pub fn bounds_over_a_flush_and_a_merge(keys_only: bool) {
    let sets = [(100, 2_400), (100, 1_500), (700, 2_400), (700, 1_500)];
    for (n, (lo, hi)) in sets.into_iter().enumerate() {
        for (flush, cache) in [(0, 0), (1, 8 << 20), (70, 0), (300, 8 << 20)] {
            for back in [false, true] {
                let s = Store::new(cache);
                let mut m = fill(&s, 300..2_000, |i| 60 + (i % 90) as usize);
                s.db.flush().unwrap();
                s.db.compact_all().unwrap();
                for i in (300..2_000).step_by(3) {
                    m.extend(fill(&s, i..i + 1, |_| 200));
                }
                s.db.flush().unwrap();
                for i in 0..3_000 {
                    if i % 11 == 4 {
                        s.db.delete(&key(2 * i)).unwrap();
                        m.remove(&key(2 * i));
                    } else if !(300..2_000).contains(&i) || i % 5 == 0 {
                        m.extend(fill(&s, i..i + 1, |_| 100));
                    }
                }
                // Odd: a bound that is no key.
                let (lo, hi) = (key(2 * lo + n as u64 % 2), key(2 * hi + n as u64 / 2));
                let want: Vec<_> = m.range(lo.clone()..hi.clone()).collect();
                let o = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
                let o = if keys_only { o.keys_only() } else { o };
                let mut it = s.db.iter(o).unwrap();
                // The other way the second time, over the tables alone.
                for (turn, back) in [back, !back].into_iter().enumerate() {
                    if back {
                        it.seek_to_last().unwrap();
                    } else {
                        it.seek_to_first().unwrap();
                    }
                    for step in 0..want.len() {
                        if turn == 0 && step == flush {
                            s.db.flush().unwrap();
                            // Newer than the iterator.
                            fill(&s, 1_400..2_500, |_| 10);
                        }
                        if turn == 0 && step == flush + 60 {
                            s.db.flush().unwrap();
                            s.db.compact_all().unwrap();
                        }
                        let at = if back { want.len() - 1 - step } else { step };
                        let what = format!("{lo:?} to {hi:?}, flush at {flush}, back {back}");
                        assert_eq!(it.key(), Some(&want[at].0[..]), "{what}, row {step}");
                        if !keys_only {
                            assert!(it.value() == Some(&want[at].1[..]), "{what}, row {step}");
                        }
                        if back {
                            it.prev().unwrap();
                        } else {
                            it.next().unwrap();
                        }
                    }
                    assert!(!it.valid(), "a row past the bound: {:?}", it.key());
                }
            }
        }
    }
}
