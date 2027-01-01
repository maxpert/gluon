//! The data that checks itself: keys, values and writes, all a function of
//! the seed, and the rule for what a reader may see.
//!
//! # Versions
//!
//! Every key belongs to one writer. A writer numbers its writes 1, 2, 3, ...
//! and does them one after the other; write `n` gives every key it touches
//! the **version** `n`, whether it sets or deletes it. [`Model::op`] is a pure
//! function of (seed, writer, `n`), so anyone can tell what a version did.
//! A value of 24 bytes or more holds its key's hash, its version, its length
//! and a checksum; a shorter one is a fixed function of key and version.
//!
//! # What a reader may see
//!
//! For each key the [`Tracker`] keeps two bounds:
//!
//! - `started`: the version the writer is about to write, stored **before**
//!   it calls the store (with the newest version that deletes the key);
//! - `floor`: the newest version known to be visible, raised **after** the
//!   store acknowledged the write, or after any reader has seen it.
//!
//! A reader loads `lo = floor` **before** its read begins (for a snapshot,
//! an iterator or a checkpoint: before it is taken), and `hi = started`
//! **after** the read ended (after it was taken). Then:
//!
//! 1. **A value must be of a version in `lo..=hi`**, and that version must
//!    have set this key. Between a write's start and its acknowledgement
//!    `lo < hi`, and both the old and the new state are legal; once a write
//!    is acknowledged, or anyone has seen it, nothing older is. Below `lo` is
//!    a stale read (or a deleted key come back), above `hi` a value nobody
//!    wrote.
//! 2. **No value is legal only if a version in `lo..=hi` deletes the key**,
//!    that is if the newest delete that started is at or above `lo`, or if
//!    no write of the key was visible (`lo = 0`).
//! 3. **One view** (a snapshot, an iterator, a `multi_get`, a checkpoint) is a
//!    prefix of each writer's writes. So if it shows a version `p` of a
//!    writer, it shows that writer's every write up to `p`: a key whose last
//!    started version is `s <= p` must be at `s` or later. This is
//!    also what finds half a batch.
//! 4. **Every fourth group of four keys is only ever written whole**, so in
//!    one view the four have the same version or are all absent.
//! 5. **A snapshot gives the same answer every time** ([`View::prints`]).
//!
//! Rules 1 and 2 hold for any read of a healthy store: the store publishes
//! a write before it returns, and a reader that starts after that loads the
//! published state. Rule 1's "or anyone has seen it" is the same argument
//! with the other reader's load in place of the acknowledgement.

use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use gluon_storage::{Db, DbIter, IterOptions, WriteBatch};

/// Writers, and so parts of the key space.
pub const WRITERS: usize = 2;
/// Keys a write of the load sets; `per_writer` is a multiple of it.
pub const SPAN: u32 = 64;
/// The self-describing part of a value: key hash, version, length, check.
const HEADER: usize = 24;

/// SplitMix64.
#[derive(Debug, Clone)]
pub struct Rng(pub u64);

pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    /// A generator of its own for the purpose `salt`.
    pub fn derive(seed: u64, salt: u64) -> Rng {
        Rng(mix(seed ^ mix(salt.wrapping_add(0x9E37_79B9_7F4A_7C15))))
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }
    /// Uniform in `0..n` (0 when `n == 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next()) * u128::from(n)) >> 64) as u64
    }
    pub fn below32(&mut self, n: u32) -> u32 {
        self.below(u64::from(n)) as u32
    }
    /// True in `n` of 1,000 cases.
    pub fn permille(&mut self, n: u64) -> bool {
        self.below(1000) < n
    }
    /// Log-uniform in `lo..=hi`.
    pub fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        lo * (hi / lo).powf(u)
    }
}

/// A checksum of the tool's own, so that it does not trust the engine's.
fn checksum(parts: &[&[u8]]) -> u64 {
    let mut h = 0x51_7C_C1_B7_27_22_0A_95u64;
    for p in parts {
        let (words, rest) = p.as_chunks::<8>();
        for w in words {
            h = (h ^ u64::from_le_bytes(*w))
                .wrapping_mul(0x9FB2_1C65_1E98_DF25)
                .rotate_left(29);
        }
        let mut last = [0u8; 8];
        last[..rest.len()].copy_from_slice(rest);
        h = (h ^ u64::from_le_bytes(last) ^ ((p.len() as u64) << 56))
            .wrapping_mul(0x9FB2_1C65_1E98_DF25)
            .rotate_left(29);
    }
    mix(h)
}

/// A value's fingerprint; never 0 or 1 ([`View::prints`]).
fn fingerprint(v: &[u8]) -> u64 {
    checksum(&[v]) | 2
}

/// What a check found.
#[derive(Debug, Clone)]
pub struct Violation {
    /// The check's name; the planted-fault tests look for it.
    pub check: &'static str,
    pub detail: String,
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.check, self.detail)
    }
}

fn bad<T>(check: &'static str, detail: String) -> Result<T, Violation> {
    Err(Violation { check, detail })
}

/// One write of a writer, on key indices local to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    /// One batch that sets a span of [`SPAN`] keys (the first writes).
    Load(u32),
    Put(u32),
    Delete(u32),
    /// Four keys written whole.
    Quad {
        start: u32,
        del: bool,
    },
    /// Single keys in one batch; true sets, false deletes.
    Batch(Vec<(u32, bool)>),
    /// A range delete.
    Range {
        start: u32,
        len: u32,
    },
    /// One batch: a range delete, then puts of the groups of four in `keep`.
    Replace {
        start: u32,
        len: u32,
        keep: u64,
    },
}

/// The key space and everything in it, as a function of the seed.
#[derive(Debug, Clone)]
pub struct Model {
    pub seed: u64,
    /// Keys per writer, a multiple of [`SPAN`].
    pub per_writer: u32,
}

impl Model {
    /// A key space whose live keys and values come to about `live` bytes.
    pub fn new(seed: u64, live: u64) -> Model {
        let probe = Model {
            seed,
            per_writer: u32::MAX / 4 / SPAN * SPAN,
        };
        let n = 200_000u64;
        let mean = (0..n)
            .map(|g| probe.size(g as u32, 1) as u64 + 21)
            .sum::<u64>()
            / n;
        // Deletes keep about one key in six absent.
        let keys = live * 6 / 5 / mean.max(1);
        let spans = (keys / WRITERS as u64 / u64::from(SPAN)).clamp(4, 200_000) as u32;
        Model {
            seed,
            per_writer: spans * SPAN,
        }
    }

    pub fn keys(&self) -> u32 {
        self.per_writer * WRITERS as u32
    }

    /// The writes that load the store: the first ones of each writer.
    pub fn load_ops(&self) -> u32 {
        self.per_writer / SPAN
    }

    /// The writer of key `g`.
    pub fn writer(&self, g: u32) -> usize {
        (g / self.per_writer) as usize
    }

    fn hash(&self, g: u32) -> u64 {
        mix(self.seed ^ mix(u64::from(g) + 0x5EED))
    }

    /// Key `g`: ascending in `g`, 11 to 31 bytes.
    pub fn key(&self, g: u32) -> Vec<u8> {
        let mut k = format!("w{}/{:08}", self.writer(g), g % self.per_writer).into_bytes();
        let mut h = self.hash(g);
        for _ in 0..h % 21 {
            h = mix(h);
            k.push(b'a' + (h % 26) as u8);
        }
        k
    }

    /// The key index of `key`, or `None` if it is no key of the model.
    pub fn parse_key(&self, key: &[u8]) -> Option<u32> {
        let (w, i) = std::str::from_utf8(key.get(..11)?).ok()?.split_once('/')?;
        let w: u32 = w.strip_prefix('w')?.parse().ok()?;
        let i: u32 = i.parse().ok()?;
        if w >= WRITERS as u32 || i >= self.per_writer {
            return None;
        }
        let g = w * self.per_writer + i;
        (self.key(g) == key).then_some(g)
    }

    /// Whether key `g` is in a group of four that is only written whole.
    pub fn whole(&self, g: u32) -> bool {
        (g / 4).is_multiple_of(4)
    }

    /// The length of key `g`'s value at `version`. The class is the key's, so
    /// the live size stays about the same.
    pub fn size(&self, g: u32, version: u32) -> usize {
        let h = mix(self.hash(g) ^ mix(u64::from(version)));
        let at = |lo: u64, hi: u64| (lo + (h >> 8) % (hi - lo + 1)) as usize;
        match self.hash(g) % 1000 {
            0..20 if !self.whole(g) => {
                if h.is_multiple_of(4) {
                    0
                } else {
                    at(0, HEADER as u64 - 1)
                }
            }
            0..700 => at(100, 500),
            700..930 => at(1 << 10, 8 << 10),
            930..998 => at(8 << 10, 64 << 10),
            _ => at(256 << 10, 1 << 20),
        }
    }

    /// Key `g`'s value at `version`, into `out`.
    pub fn value(&self, g: u32, version: u32, out: &mut Vec<u8>) {
        out.clear();
        let len = self.size(g, version);
        let kh = self.hash(g);
        let mut rng = Rng(mix(kh ^ mix(u64::from(version) ^ 0xB0D7)));
        if len < HEADER {
            while out.len() < len {
                out.extend_from_slice(&rng.next().to_le_bytes());
            }
            out.truncate(len);
            return;
        }
        out.extend_from_slice(&kh.to_le_bytes());
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(len as u32).to_le_bytes());
        out.extend_from_slice(&[0; 8]);
        // Records that a dictionary helps, random bytes, or some of each.
        let text = match kh % 1000 {
            0..700 => 8,
            700..930 => 5,
            _ => (kh >> 32) % 9,
        };
        while out.len() < len {
            let r = rng.next();
            if r % 8 < text {
                const STATUS: [&str; 4] = ["active", "pending", "suspended", "closed"];
                out.extend_from_slice(b"{\"account\":\"");
                out.extend_from_slice(format!("{:010}", (r >> 8) % 10_000_000_000).as_bytes());
                out.extend_from_slice(b"\",\"status\":\"");
                out.extend_from_slice(STATUS[(r >> 4) as usize % 4].as_bytes());
                out.extend_from_slice(b"\",\"region\":\"eu-west-1\",\"balance\":");
                out.extend_from_slice(format!("{}", (r >> 40) % 100_000).as_bytes());
                out.extend_from_slice(b",\"currency\":\"EUR\"},");
            } else {
                for _ in 0..12 {
                    out.extend_from_slice(&rng.next().to_le_bytes());
                }
            }
        }
        out.truncate(len);
        let c = checksum(&[&out[..16], &out[HEADER..]]);
        out[16..24].copy_from_slice(&c.to_le_bytes());
    }

    /// The version a value of [`HEADER`] bytes or more says it is, after its
    /// checksum, key and length held.
    fn parse_value(&self, g: u32, v: &[u8]) -> Result<u32, String> {
        let word = |at: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&v[at..at + 8]);
            u64::from_le_bytes(b)
        };
        if checksum(&[&v[..16], &v[HEADER..]]) != word(16) {
            return Err("its checksum does not hold".into());
        }
        if word(0) != self.hash(g) {
            return Err("it is another key's value".into());
        }
        let (version, len) = (word(8) as u32, (word(8) >> 32) as usize);
        if len != v.len() || len != self.size(g, version) {
            return Err(format!("version {version} has another length"));
        }
        Ok(version)
    }

    /// Whether `v` is key `g`'s value at exactly `version`.
    pub fn is_value(&self, g: u32, version: u32, v: &[u8]) -> bool {
        if v.len() >= HEADER {
            return self.parse_value(g, v) == Ok(version);
        }
        let mut want = Vec::new();
        v.len() == self.size(g, version) && {
            self.value(g, version, &mut want);
            want == v
        }
    }

    /// Write `n` (from 1) of writer `w`.
    pub fn op(&self, w: usize, n: u32) -> Op {
        if n <= self.load_ops() {
            return Op::Load((n - 1) * SPAN);
        }
        let mut r = Rng::derive(self.seed, (w as u64 + 1) << 40 | u64::from(n));
        let kind = r.below(1000);
        match kind {
            0..800 => Op::Put(self.single(&mut r)),
            800..840 => Op::Delete(self.single(&mut r)),
            840..908 => Op::Quad {
                start: self.pick(&mut r) / 16 * 16,
                del: kind >= 900,
            },
            908..994 => {
                let mut keys: Vec<(u32, bool)> = (0..2 + r.below(15))
                    .map(|_| (self.single(&mut r), !r.permille(100)))
                    .collect();
                keys.sort_unstable();
                keys.dedup_by_key(|k| k.0);
                Op::Batch(keys)
            }
            994..996 => {
                let len = if r.permille(20) {
                    self.per_writer / 64 / 4 * 4 + 4
                } else {
                    4 * (1 + r.below32(32))
                };
                let start = r.below32((self.per_writer - len) / 4 + 1) * 4;
                Op::Range { start, len }
            }
            _ => Op::Replace {
                start: self.pick(&mut r) / SPAN * SPAN,
                len: SPAN,
                keep: r.next(),
            },
        }
    }

    /// Half of the picks fall on the first twentieth of the keys.
    pub fn pick(&self, r: &mut Rng) -> u32 {
        let n = self.per_writer;
        let among = if r.permille(500) { n / 20 + 1 } else { n };
        r.below32(among)
    }

    /// A key that is written alone.
    fn single(&self, r: &mut Rng) -> u32 {
        let i = self.pick(r);
        // Both writers' parts start at a multiple of 16, so this holds for
        // local indices too.
        if self.whole(i) { i + 4 } else { i }
    }

    /// What `op` does to the writer's key `i`: `Some(true)` sets it,
    /// `Some(false)` deletes it.
    fn effect(&self, op: &Op, i: u32) -> Option<bool> {
        let within = |start: u32, len: u32| (start..start + len).contains(&i);
        match op {
            Op::Load(s) => within(*s, SPAN).then_some(true),
            Op::Put(k) => (*k == i).then_some(true),
            Op::Delete(k) => (*k == i).then_some(false),
            Op::Quad { start, del } => within(*start, 4).then_some(!del),
            Op::Batch(keys) => keys.iter().find(|k| k.0 == i).map(|k| k.1),
            Op::Range { start, len } => within(*start, *len).then_some(false),
            Op::Replace { start, len, keep } => {
                within(*start, *len).then(|| keep >> ((i - start) / 4) & 1 == 1)
            }
        }
    }

    /// Every key write `n` of writer `w` touches, and whether it sets it.
    pub fn effects(&self, w: usize, op: &Op) -> Vec<(u32, bool)> {
        let keys: Vec<u32> = match op {
            Op::Load(s) => (*s..s + SPAN).collect(),
            Op::Put(k) | Op::Delete(k) => vec![*k],
            Op::Quad { start, .. } => (*start..start + 4).collect(),
            Op::Batch(keys) => keys.iter().map(|k| k.0).collect(),
            Op::Range { start, len } | Op::Replace { start, len, .. } => {
                (*start..start + len).collect()
            }
        };
        let base = w as u32 * self.per_writer;
        keys.into_iter()
            .filter_map(|i| Some((base + i, self.effect(op, i)?)))
            .collect()
    }

    /// Whether version `v` set key `g`.
    fn sets(&self, g: u32, v: u32) -> bool {
        v > 0 && self.effect(&self.op(self.writer(g), v), g % self.per_writer) == Some(true)
    }

    /// The bounds of a range delete; no upper bound for the last keys of all.
    fn range(&self, w: usize, start: u32, len: u32) -> (Vec<u8>, Option<Vec<u8>>) {
        let s = w as u32 * self.per_writer + start;
        let e = s + len;
        (self.key(s), (e < self.keys()).then(|| self.key(e)))
    }

    /// Does write `n`. `sync` is for batches; single writes follow
    /// `Options::sync_writes`, which the caller sets to the same.
    pub fn apply(
        &self,
        db: &Db,
        w: usize,
        n: u32,
        op: &Op,
        sync: bool,
        keep: impl Fn(usize) -> bool,
    ) -> gluon_storage::Result<()> {
        let base = w as u32 * self.per_writer;
        let mut v = Vec::new();
        match op {
            Op::Put(k) => {
                self.value(base + k, n, &mut v);
                db.put(&self.key(base + k), &v)?;
            }
            Op::Delete(k) => {
                db.delete(&self.key(base + k))?;
            }
            Op::Range { start, len } => {
                let (s, e) = self.range(w, *start, *len);
                db.delete_range(&s, e.as_deref())?;
            }
            _ => {
                let mut b = WriteBatch::new();
                let replace = matches!(op, Op::Replace { .. });
                if let Op::Replace { start, len, .. } = op {
                    let (s, e) = self.range(w, *start, *len);
                    b.delete_range(&s, e.as_deref());
                }
                for (at, (g, set)) in self.effects(w, op).into_iter().enumerate() {
                    if !keep(at) {
                        continue;
                    }
                    if set {
                        self.value(g, n, &mut v);
                        b.put(&self.key(g), &v);
                    } else if !replace {
                        b.delete(&self.key(g));
                    }
                }
                db.write(&b, sync)?;
            }
        }
        Ok(())
    }
}

/// `started` as one word: the version, and the newest one that deletes.
pub fn pack(version: u32, last_delete: u32) -> u64 {
    u64::from(version) << 32 | u64::from(last_delete)
}
pub fn version_of(s: u64) -> u32 {
    (s >> 32) as u32
}
pub fn last_delete_of(s: u64) -> u32 {
    s as u32
}
/// `s` after the version `n` set or deleted the key.
pub fn step(s: u64, n: u32, set: bool) -> u64 {
    pack(n, if set { last_delete_of(s) } else { n })
}
/// Whether the key has a value in state `s`.
pub fn alive(s: u64) -> bool {
    version_of(s) > last_delete_of(s)
}

/// The two bounds of every key (see the module docs).
#[derive(Debug)]
pub struct Tracker {
    floor: Vec<AtomicU32>,
    started: Vec<AtomicU64>,
}

impl Tracker {
    pub fn new(keys: u32) -> Tracker {
        Tracker {
            floor: (0..keys).map(|_| AtomicU32::new(0)).collect(),
            started: (0..keys).map(|_| AtomicU64::new(0)).collect(),
        }
    }
    pub fn floor(&self, g: u32) -> u32 {
        self.floor[g as usize].load(Ordering::SeqCst)
    }
    pub fn started(&self, g: u32) -> u64 {
        self.started[g as usize].load(Ordering::SeqCst)
    }
    /// Only key `g`'s writer calls this, before the write.
    pub fn start(&self, g: u32, n: u32, set: bool) {
        let s = self.started(g);
        self.started[g as usize].store(step(s, n, set), Ordering::SeqCst);
    }
    /// Version `v` of `g` is visible.
    pub fn raise(&self, g: u32, v: u32) {
        self.floor[g as usize].fetch_max(v, Ordering::SeqCst);
    }
}

/// What a legal read showed of a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seen {
    /// No value, by some delete in the bounds (which one is not known).
    Absent,
    /// The value of this version.
    At(u32),
    /// A value too short to say its version, equal to a legal one's.
    Short,
}

impl Model {
    /// Rules 1 and 2 for one key.
    pub fn judge(&self, g: u32, lo: u32, hi: u64, value: Option<&[u8]>) -> Result<Seen, Violation> {
        let top = version_of(hi);
        let ctx = || {
            format!(
                "key {} (acknowledged or seen: version {lo}, started: {top}, newest delete: {})",
                String::from_utf8_lossy(&self.key(g)),
                last_delete_of(hi)
            )
        };
        let Some(v) = value else {
            if lo == 0 || last_delete_of(hi) >= lo {
                return Ok(Seen::Absent);
            }
            return bad("lost value", format!("no value for {}", ctx()));
        };
        if v.len() < HEADER {
            // The two likely versions first.
            let legal = |n: u32| n >= lo && self.sets(g, n) && self.is_value(g, n, v);
            if legal(lo) || legal(top) || (lo..=top).any(legal) {
                return Ok(Seen::Short);
            }
            return bad(
                "wrong value",
                format!("{} bytes that no legal version has, {}", v.len(), ctx()),
            );
        }
        let n = match self.parse_value(g, v) {
            Ok(n) => n,
            Err(why) => {
                return bad(
                    "wrong value",
                    format!("{why}, {} bytes, {}", v.len(), ctx()),
                );
            }
        };
        if n < lo {
            let last = self.op(self.writer(g), lo);
            let deleted = self.effect(&last, g % self.per_writer) == Some(false);
            let check = if deleted {
                "deleted key came back"
            } else {
                "stale value"
            };
            return bad(check, format!("version {n} of {}", ctx()));
        }
        if n > top || !self.sets(g, n) {
            return bad("value nobody wrote", format!("version {n} of {}", ctx()));
        }
        Ok(Seen::At(n))
    }
}

impl Tracker {
    /// A read of one key, whose `lo` was loaded before it: judged, and the
    /// floor raised to what it showed.
    pub fn check_read(
        &self,
        m: &Model,
        g: u32,
        lo: u32,
        v: Option<&[u8]>,
    ) -> Result<(), Violation> {
        let hi = self.started(g);
        match m.judge(g, lo, hi, v)? {
            Seen::At(n) => self.raise(g, n),
            // The one version above `lo` that can explain it: now visible.
            Seen::Absent if last_delete_of(hi) == version_of(hi) && version_of(hi) == lo + 1 => {
                self.raise(g, lo + 1);
            }
            _ => {}
        }
        Ok(())
    }
}

/// One consistent view of the keys in `range`: the bounds around the moment
/// it was taken, and what it has shown so far.
#[derive(Debug)]
pub struct View {
    pub range: Range<u32>,
    lo: Vec<u32>,
    hi: Vec<u64>,
    /// For a snapshot, per key: 0 not read yet, 1 absent, else the
    /// fingerprint of its value.
    prints: Vec<u64>,
    /// The newest version seen of each writer.
    top: [u32; WRITERS],
}

impl View {
    /// Room for a view of every key, touched, so that a held one does not
    /// change the memory of the process.
    pub fn with_room(m: &Model) -> View {
        let n = m.keys() as usize;
        let mut v = View {
            range: 0..0,
            lo: vec![1; n],
            hi: vec![1; n],
            prints: vec![1; n],
            top: [0; WRITERS],
        };
        v.clear();
        v
    }

    fn clear(&mut self) {
        self.lo.clear();
        self.hi.clear();
        self.prints.clear();
        self.top = [0; WRITERS];
    }

    /// Takes a view of `range` with `take`, between the loads of its bounds.
    /// `repeat`: it will be read more than once (a snapshot).
    pub fn take<T>(
        &mut self,
        t: &Tracker,
        range: Range<u32>,
        repeat: bool,
        take: impl FnOnce() -> T,
    ) -> T {
        self.clear();
        self.range = range.clone();
        self.lo.extend(range.clone().map(|g| t.floor(g)));
        let r = take();
        self.hi.extend(range.clone().map(|g| t.started(g)));
        if repeat {
            self.prints.resize(range.len(), 0);
        }
        r
    }

    /// A view with bounds of its own (the parent of `kill`).
    pub fn with_bounds(lo: Vec<u32>, hi: Vec<u64>) -> View {
        View {
            range: 0..lo.len() as u32,
            lo,
            hi,
            prints: Vec::new(),
            top: [0; WRITERS],
        }
    }

    /// One key as the view shows it: rules 1, 2 and 5.
    fn see(&mut self, m: &Model, g: u32, v: Option<&[u8]>) -> Result<Seen, Violation> {
        let at = (g - self.range.start) as usize;
        if let Some(p) = self.prints.get_mut(at) {
            let now = v.map_or(1, fingerprint);
            if *p != 0 && *p != now {
                return bad(
                    "snapshot changed",
                    format!(
                        "key {} gave two answers at one snapshot",
                        String::from_utf8_lossy(&m.key(g))
                    ),
                );
            }
            *p = now;
        }
        let seen = m.judge(g, self.lo[at], self.hi[at], v)?;
        if let Seen::At(n) = seen {
            let top = &mut self.top[m.writer(g)];
            *top = n.max(*top);
        }
        Ok(seen)
    }

    /// Checks what the view shows of the keys `part` (whole groups of four):
    /// `items` hands over the keys found, in order, or in reverse order. With
    /// `raise`, what the view showed counts as seen from now on.
    pub fn check(
        &mut self,
        m: &Model,
        raise: Option<&Tracker>,
        part: Range<u32>,
        forward: bool,
        items: impl FnOnce(&mut Item<'_>) -> Result<(), Violation>,
    ) -> Result<u64, Violation> {
        let mut seen: Vec<Seen> = vec![Seen::Absent; part.len()];
        // Keys of the part already accounted for, in scan order.
        let mut done = 0u32;
        let mut found = 0u64;
        let at = |i: u32| {
            if forward {
                part.start + i
            } else {
                part.end - 1 - i
            }
        };
        items(&mut |key, value| {
            let name = String::from_utf8_lossy(key).into_owned();
            let Some(g) = m.parse_key(key).filter(|g| part.contains(g)) else {
                return bad("unknown key", format!("{name} in a read of keys {part:?}"));
            };
            let i = if forward {
                g - part.start
            } else {
                part.end - 1 - g
            };
            if i < done {
                return bad("order", format!("{name} came again or out of order"));
            }
            for j in done..i {
                self.see(m, at(j), None)?;
            }
            done = i + 1;
            found += 1;
            seen[(g - part.start) as usize] = self.see(m, g, Some(value))?;
            Ok(())
        })?;
        for j in done..part.len() as u32 {
            self.see(m, at(j), None)?;
        }
        for g in part.clone() {
            let i = (g - part.start) as usize;
            if let (Some(t), Seen::At(n)) = (raise, seen[i]) {
                t.raise(g, n);
            }
            // Rule 4.
            if g % 4 == 0 && m.whole(g) && seen[i..i + 4].iter().any(|s| *s != seen[i]) {
                return bad(
                    "torn batch",
                    format!(
                        "the four keys from {} are only written together, but one view shows {:?}",
                        String::from_utf8_lossy(&m.key(g)),
                        &seen[i..i + 4]
                    ),
                );
            }
            // Rule 3.
            let hi = self.hi[(g - self.range.start) as usize];
            let (s, top) = (version_of(hi), self.top[m.writer(g)]);
            if s == 0 || s > top {
                continue;
            }
            let ok = match seen[i] {
                Seen::At(n) => n >= s,
                Seen::Absent => last_delete_of(hi) == s,
                Seen::Short => true,
            };
            if !ok {
                return bad(
                    "gap in a view",
                    format!(
                        "it shows write {top} of the writer, but key {} as {:?}, before write {s}",
                        String::from_utf8_lossy(&m.key(g)),
                        seen[i]
                    ),
                );
            }
        }
        Ok(found)
    }
}

/// Takes one key and value of a read ([`View::check`]).
pub type Item<'a> = dyn FnMut(&[u8], &[u8]) -> Result<(), Violation> + 'a;

/// Why a scan stopped: the store returned an error, or a check failed.
#[derive(Debug)]
pub enum ScanError {
    Store(gluon_storage::Error),
    Check(Violation),
}

impl From<gluon_storage::Error> for ScanError {
    fn from(e: gluon_storage::Error) -> Self {
        ScanError::Store(e)
    }
}
impl From<Violation> for ScanError {
    fn from(v: Violation) -> Self {
        ScanError::Check(v)
    }
}

/// Checks `part` of `view` by `it`, whose bounds are `part`'s and which reads
/// at the view. At the item number `turn` the iterator also goes one back and
/// forth again. `slow` runs after every item.
#[allow(clippy::too_many_arguments)]
pub fn check_iter(
    m: &Model,
    raise: Option<&Tracker>,
    view: &mut View,
    it: &mut DbIter<'_>,
    part: Range<u32>,
    forward: bool,
    turn: Option<u64>,
    mut slow: impl FnMut(),
) -> Result<u64, ScanError> {
    let mut err: Option<gluon_storage::Error> = None;
    let r = view.check(m, raise, part, forward, |item| {
        let mut walk = || -> Result<(), ScanError> {
            if forward {
                it.seek_to_first()?;
            } else {
                it.seek_to_last()?;
            }
            let mut n = 0u64;
            while let (Some(k), Some(v)) = (it.key(), it.value()) {
                item(k, v)?;
                slow();
                if turn == Some(n) {
                    let here = k.to_vec();
                    turn_around(it, &here, forward)?;
                }
                n += 1;
                if forward {
                    it.next()?;
                } else {
                    it.prev()?;
                }
            }
            // A value that could not be read: the next move returns its error.
            if it.valid() {
                it.next()?;
            }
            Ok(())
        };
        match walk() {
            Ok(()) => Ok(()),
            Err(ScanError::Check(v)) => Err(v),
            Err(ScanError::Store(e)) => {
                err = Some(e);
                Ok(())
            }
        }
    });
    // A read that failed stopped early: its error comes first, not the keys
    // that then seem missing.
    match err {
        Some(e) => Err(ScanError::Store(e)),
        None => Ok(r?),
    }
}

/// From `here`, one step against the scan and one along it: back at `here`.
fn turn_around(it: &mut DbIter<'_>, here: &[u8], forward: bool) -> Result<(), ScanError> {
    if forward {
        it.prev()?
    } else {
        it.next()?
    }
    match it.key() {
        // Nothing on that side.
        None if forward => it.seek(here)?,
        None => it.seek_for_prev(here)?,
        Some(k) if (k < here) == forward && k != here => {
            if forward {
                it.next()?
            } else {
                it.prev()?
            }
        }
        Some(k) => {
            return Err(ScanError::Check(Violation {
                check: "order",
                detail: format!(
                    "one step back from {} is {}",
                    String::from_utf8_lossy(here),
                    String::from_utf8_lossy(k)
                ),
            }));
        }
    }
    if it.key() == Some(here) {
        return Ok(());
    }
    Err(ScanError::Check(Violation {
        check: "order",
        detail: format!(
            "back and forth from {} ends at {:?}",
            String::from_utf8_lossy(here),
            it.key().map(String::from_utf8_lossy)
        ),
    }))
}

/// Checks every key of the store at the view `view` was taken at: `at` the
/// snapshot, or now, when nothing writes.
pub fn check_all(m: &Model, view: &mut View, db: &Db, forward: bool) -> Result<u64, ScanError> {
    let mut it = db.iter(IterOptions::default())?;
    check_iter(m, None, view, &mut it, 0..m.keys(), forward, None, || {})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Model {
        Model::new(7, 32 << 20)
    }

    /// Every version below `n` applied to one key's bounds.
    fn state(m: &Model, g: u32, n: u32) -> u64 {
        let w = m.writer(g);
        (1..=n).fold(0, |s, v| match m.effect(&m.op(w, v), g % m.per_writer) {
            Some(set) => step(s, v, set),
            None => s,
        })
    }

    #[test]
    fn keys_ascend_and_parse_back() {
        let m = model();
        let mut last = Vec::new();
        for g in 0..m.keys() {
            let k = m.key(g);
            assert!(k > last, "key {g}");
            assert_eq!(m.parse_key(&k), Some(g));
            last = k;
        }
        assert_eq!(m.parse_key(b"w0/00000000?"), None);
        assert_eq!(m.parse_key(b"w9/00000000"), None);
        assert_eq!(m.parse_key(b""), None);
    }

    #[test]
    fn effects_agree_and_whole_groups_stay_whole() {
        let m = model();
        for w in 0..WRITERS {
            for n in 1..m.load_ops() + 20_000 {
                let op = m.op(w, n);
                let e = m.effects(w, &op);
                assert!(!e.is_empty(), "{op:?}");
                for pair in e.windows(2) {
                    assert!(pair[0].0 < pair[1].0, "{op:?}");
                }
                for &(g, set) in &e {
                    assert_eq!(m.writer(g), w, "{op:?}");
                    if m.whole(g) {
                        let first = g / 4 * 4;
                        for h in first..first + 4 {
                            assert!(e.contains(&(h, set)), "{op:?} splits {first}");
                        }
                    }
                }
            }
        }
    }

    /// The load sets every key and the writes then delete some, so the live
    /// data shrinks until sets and deletes balance. Disk use is compared per
    /// live byte, so that has to be over before the second hour of a run of
    /// 4 hours. Here with a sixteenth of the keys and of the writes (880 a
    /// second at the defaults).
    #[test]
    fn live_data_has_settled_by_the_second_hour() {
        let m = Model::new(7, (1536 << 20) / 16);
        let mut keys = vec![0u64; m.keys() as usize];
        let mut live = 0u64;
        let mut hours = [0u64; 5];
        let hour = 880 * 3600 / 16 / WRITERS as u32;
        for n in 1..=m.load_ops() + 4 * hour {
            for w in 0..WRITERS {
                for (g, set) in m.effects(w, &m.op(w, n)) {
                    let s = &mut keys[g as usize];
                    if alive(*s) {
                        live -= m.size(g, version_of(*s)) as u64;
                    }
                    *s = step(*s, n, set);
                    if set {
                        live += m.size(g, n) as u64;
                    }
                }
            }
            if n == m.load_ops() {
                hours[0] = live;
            } else if n > m.load_ops() {
                hours[((n - m.load_ops() - 1) / hour) as usize + 1] += live / u64::from(hour);
            }
        }
        println!("live bytes after the load, then the mean of each hour: {hours:?}");
        let (second, last) = (hours[2] as f64, hours[4] as f64);
        assert!((last / second - 1.0).abs() < 0.01, "{hours:?}");
    }

    #[test]
    fn values_have_every_size_and_every_flipped_byte_shows() {
        let m = Model::new(7, 1 << 30);
        let (mut empty, mut big, mut v) = (0, 0, Vec::new());
        for g in 0..m.keys() {
            let len = m.size(g, 1);
            assert!(len <= 1 << 20);
            empty += u32::from(len == 0);
            big += u32::from(len > 256 << 10);
        }
        assert!(empty > 0 && big > 0, "{empty} empty, {big} big");
        for g in (0..m.keys())
            .filter(|&g| (24..400).contains(&m.size(g, 1)))
            .take(40)
        {
            m.value(g, 1, &mut v);
            assert!(m.is_value(g, 1, &v) && !m.is_value(g, 2, &v));
            assert!(!m.is_value(g + 1, 1, &v));
            for i in 0..v.len() {
                v[i] ^= 0x10;
                assert_eq!(
                    m.judge(g, 1, pack(1, 0), Some(&v)).unwrap_err().check,
                    "wrong value"
                );
                v[i] ^= 0x10;
            }
        }
    }

    /// Rules 1 and 2, on a key that was set, set again and deleted.
    #[test]
    fn the_rule_accepts_both_sides_of_a_write_and_nothing_else() {
        let m = model();
        let find = |want: &[bool]| {
            (0..m.keys())
                .filter(|&g| m.size(g, 1) >= HEADER)
                .find_map(|g| {
                    let w = m.writer(g);
                    let hits: Vec<(u32, bool)> = (1..4000)
                        .filter_map(|n| Some((n, m.effect(&m.op(w, n), g % m.per_writer)?)))
                        .take(want.len())
                        .collect();
                    let kinds: Vec<bool> = hits.iter().map(|h| h.1).collect();
                    (kinds == want).then(|| (g, hits.iter().map(|h| h.0).collect::<Vec<_>>()))
                })
                .expect("a key with that history")
        };
        let (g, n) = find(&[true, true, false, true]);
        let value = |v: u32| {
            let mut b = Vec::new();
            m.value(g, v, &mut b);
            b
        };
        let check = |lo: u32, started: u32, v: Option<u32>| {
            let b = v.map(value);
            m.judge(g, lo, state(&m, g, started), b.as_deref())
                .map_err(|v| v.check)
        };
        // At rest: exactly the current one.
        assert_eq!(check(n[1], n[1], Some(n[1])), Ok(Seen::At(n[1])));
        assert_eq!(check(n[1], n[1], Some(n[0])), Err("stale value"));
        assert_eq!(check(n[1], n[1], None), Err("lost value"));
        // While the delete is under way: the old value, or none.
        assert_eq!(check(n[1], n[2], Some(n[1])), Ok(Seen::At(n[1])));
        assert_eq!(check(n[1], n[2], None), Ok(Seen::Absent));
        assert_eq!(check(n[1], n[2], Some(n[0])), Err("stale value"));
        // Once it is acknowledged: none.
        assert_eq!(check(n[2], n[2], None), Ok(Seen::Absent));
        assert_eq!(check(n[2], n[2], Some(n[1])), Err("deleted key came back"));
        // While the next set is under way: none, or the new value.
        assert_eq!(check(n[2], n[3], None), Ok(Seen::Absent));
        assert_eq!(check(n[2], n[3], Some(n[3])), Ok(Seen::At(n[3])));
        // A write that has not started, and a version that is another key's.
        assert_eq!(check(n[1], n[1], Some(n[3])), Err("value nobody wrote"));
        assert_eq!(check(n[0], n[1], Some(n[0] + 1)), Err("value nobody wrote"));
        // The load's write is the first: before it, nothing.
        assert_eq!(check(0, 0, None), Ok(Seen::Absent));
    }
}
