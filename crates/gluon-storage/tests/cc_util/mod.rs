//! Shared support for the tests of tables with packed values: `tests/cc_verify.rs`,
//! `tests/cc_repair.rs`, `tests/cc_pool.rs`, `tests/cc_canary.rs`, and `tests/cd_util` and its
//! tests.
//!
//! # The interface under test
//!
//! ```text
//! gluon_storage::verify
//!   Rule::{F1..F17}                      codec rules, on every table (runs or ILV)
//!   RuleFault { .., slot: Option<u16> }  F14's slot; a failed decode's slot
//!   TableReport { .., packed_values }    packed entries the verify decoded
//! gluon-fsck: `packed_values=N` on a table line, ` slot=N` in a rule's
//!   brackets; JSON `packed_values` per table report and `slot` per problem.
//! gluon_storage::compress
//!   DECODER_CONTEXT_BYTES, MAX_DECODER_CONTEXTS, DEFAULT_DECODER_CONTEXTS
//!   CompressionOptions { decoder_contexts }        Options::compression
//!   DecoderPool::{new, with_level, contexts, memory_bytes, checkout, stats}
//!   PooledDecoder::{unpack_into, unpack_ref, memory_bytes}
//!   PoolStats { checkouts, rebinds, waits }
//!   held_by_this_thread()
//! gluon_storage::budget
//!   decoder_pool_bytes(&Options)                  N × DECODER_CONTEXT_BYTES
//!   MemoryUsage { .., decoder_pool: Share }       taken from the metadata share
//! ```
//!
//! # The packed store ([`packed_store`])
//!
//! The fixture makes its own codec-1 table, so that a test controls exactly which values are
//! packed: the engine writes the entries raw (one flush, `Inline` background), the test reads the
//! table back entry by entry and writes it again through `Table2Builder` with its packing calls
//! (`set_dictionary`, `add_packed`), under the same identity, then rewrites the manifest record's
//! size, seq range and entry count from the new footer (`verify_util::install_manifest`). Every
//! packable value (over 512 B and accepted by `ValueEncoder::pack`, the adapter's own gate and
//! verify-after-encode) is stored packed; the rest raw.
//!
//! Two shapes ([`Shape`]):
//!
//! - **`L0`:** every key written once (old values) and compacted into an
//!   L1 table first, then rewritten or deleted (one key in ten) and
//!   flushed into the L0 table that is packed: it holds tombstones, inline
//!   raw values, raw run values (incompressible), packed values inline
//!   (kind 2, stored at or under 512 B) and in the run or stream (kind 5),
//!   and one large value (70,000 B). Both packed kinds occur with and
//!   without the dictionary: one key in ten holds repetitive text that
//!   packs to kind 2 even with no dictionary ([`value`]).
//! - **`L1`:** the same values written once, flushed and compacted: one
//!   bottom table (no tombstones, seqs zeroed), loaded on demand and not
//!   pinned, so `Db::empty_table_cache` unloads it.
//!
//! Each shape is built under `Runs` or `Interleaved { max_back: 4 }`, with
//! a 20,000 B dictionary (slot 1) or none (slot 0). [`Plant`]s write one
//! packed value wrong through the builder, which checks only F6 on the
//! varint: `raw_len + 1` (an F7 `LengthMismatch` at decode) or one byte
//! past the block (simdlz's `8 + comp_len` binding, F9). [`plant_f6`]
//! rewrites a kind 2 value's varint in its key page and reseals it.
//!
//! **Tables rewritten as twins** (`tests/cd_util`, `cd_get`, `cd_scan`, and the `cc_*` tests): the
//! rewrite is [`repack`] (any table, any dictionary source, written as the packed table or as one
//! of its twins, [`Twin`]) and [`install_tables`] (the manifest records); [`Spec::with_value`]
//! replaces a key's value (and, optionally, its stored bytes, added as they are). The stored twin
//! writes each packed value's stored bytes raw (the packed table's layout, codec 0); the raw twin
//! writes every value raw.
//!
//! Every failure message names what it built; seeded tests name their
//! seed.

#![allow(dead_code, unused_imports)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use gluon_storage::compress::{Packed, TableEncDict, ValueEncoder};
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, Seq};
use gluon_storage::page::{BuilderConfig, PAGE_SIZE, PageBuf, ValueKind};
use gluon_storage::table2::{MemSink, Table2, Table2Builder, Table2Options};
use gluon_storage::{Db, Options, WriteBatch};

use crate::verify_util::{self, TableInfo};

/// The store's cutoff `C` (`Options::inline_value_max`, the default 512):
/// a packed value stored in at most this many bytes is kind 2.
pub const C: usize = 512;
/// `min_value_bytes` of the fixtures, in the packer and in [`opts`] (not the
/// default).
pub const MIN_VALUE: usize = 512;
/// Keys in the packed table.
pub const KEYS: u64 = 200;
/// The large value's key index and length.
pub const LARGE_AT: u64 = 7;
pub const LARGE_LEN: usize = 70_000;

/// Key `i`.
pub fn key(i: u64) -> Vec<u8> {
    format!("cc/key{i:06}").into_bytes()
}

/// Newest view: key → value (`None` for a deleted key).
pub type Model = BTreeMap<Vec<u8>, Option<Vec<u8>>>;

const WORDS: [&str; 16] = [
    "gluon",
    "packed",
    "value",
    "region",
    "stream",
    "carried",
    "dictionary",
    "slot",
    "verify",
    "repair",
    "decoder",
    "context",
    "budget",
    "share",
    "metadata",
    "page",
];

/// Compressible JSON-ish text of `n` bytes.
pub fn text(r: &mut SimRng, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 96);
    while v.len() < n {
        let rec = format!(
            "{{\"id\":{},\"k\":\"{} {}\",\"t\":[\"{}\"],\"ok\":{}}}\n",
            r.below(100_000),
            WORDS[r.below(16) as usize],
            WORDS[r.below(16) as usize],
            WORDS[r.below(16) as usize],
            r.below(2) == 1
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

/// `n` incompressible bytes.
pub fn noise(r: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| r.next_u64() as u8).collect()
}

/// The fixed dictionary's bytes (20,000 B of the same text).
pub fn dict_source() -> Vec<u8> {
    text(&mut SimRng::new(0xCC_D1C7), 20_000)
}

/// The value of key `i` in the packed table.
pub fn value(i: u64) -> Vec<u8> {
    let mut r = SimRng::new(0xCC00_0000 ^ i);
    if i == LARGE_AT {
        return noise(&mut r, LARGE_LEN);
    }
    match i % 10 {
        1 | 2 => {
            let n = 1_500 + r.below(1_500) as usize;
            text(&mut r, n)
        }
        3 | 8 => {
            let n = 6_000 + r.below(6_000) as usize;
            text(&mut r, n)
        }
        4 => {
            let n = 700 + r.below(300) as usize;
            noise(&mut r, n)
        }
        9 => {
            // One 150-250 B noise unit repeated to 700-1,400 B: it packs
            // to about the unit (under `C`, so kind 2) with or without a
            // dictionary, so every spec has kind 2 entries (without one
            // the 1,500-3,000 B text above packs to 645-1,170 B: kind 5).
            // The unit is noise so the stored length stays at 128 B or
            // more: its varint is as wide as `raw_len`'s (`plant_f6`).
            let unit = 150 + r.below(100) as usize;
            let u = noise(&mut r, unit);
            let n = 700 + r.below(700) as usize;
            u.iter().copied().cycle().take(n).collect()
        }
        _ => {
            let n = 10 + r.below(90) as usize;
            text(&mut r, n)
        }
    }
}

/// Whether key `i` is deleted in the `L0` shape.
pub fn deleted(i: u64) -> bool {
    i.is_multiple_of(10)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    L0,
    L1,
}

/// A packed value written wrong on purpose (through the builder).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plant {
    /// `varint(raw_len + 1)` then the right block: the decode gives
    /// `raw_len` bytes, not `raw_len + 1` (F7, simdlz `LengthMismatch`).
    LenPlusOne,
    /// The block's first match points before the start of the dictionary
    /// (F7, simdlz `BadOffset`).
    BadOffset,
    /// The block cut to its first two bytes (F9, simdlz `BadHeader`). Such
    /// a value is stored in 5 bytes at most, so it is always kind 2.
    CutTo2,
    /// The op count in the block's header set to 0 (F9, simdlz
    /// `Unsupported`).
    NoOps,
}

/// The stored bytes `s` (`varint raw_len`, one simdlz block) of a value,
/// written wrong as `p` says.
pub fn planted(s: &[u8], p: Plant) -> Vec<u8> {
    let (raw_len, at) = varint(s);
    let mut out = s.to_vec();
    match p {
        Plant::LenPlusOne => {
            let mut v = leb(raw_len + 1);
            assert_eq!(v.len(), at, "test bug: the varint's width");
            v.extend_from_slice(&s[at..]);
            out = v;
        }
        Plant::BadOffset => {
            // The offsets are written backwards from the tokens, one byte
            // per op at the block's end: these two bytes are the first
            // match's offset (or, narrow, most of it).
            let (ops, _) = block_ops(s);
            let tokens = s.len() - ops;
            out[tokens - 2..tokens].fill(0xFF);
        }
        Plant::CutTo2 => out.truncate(at + 2),
        Plant::NoOps => {
            let (_, narrow) = block_ops(s);
            out[at] = 0;
            out[at + 1] = u8::from(narrow) << 7;
        }
    }
    out
}

/// The op count and the narrow flag in the header of `s`'s block: a `u16`,
/// whose bit 15 is the flag when `raw_len` is at most 4,096.
fn block_ops(s: &[u8]) -> (usize, bool) {
    let (raw_len, at) = varint(s);
    let h = u16::from_le_bytes([s[at], s[at + 1]]);
    let narrow = raw_len <= 4096 && h >> 15 == 1;
    let ops = usize::from(if narrow { h & 0x7FFF } else { h });
    assert!(
        ops > 0 && at + 2 + 2 + ops <= s.len(),
        "not a coded block of the current format: {ops} ops in {} B",
        s.len() - at
    );
    (ops, narrow)
}

/// How the rewritten table stores each value the packer accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Twin {
    /// Packed (kinds 2 and 5): the packed store.
    #[default]
    Packed,
    /// The stored twin: each packed value's stored bytes written as a raw
    /// value (kind 0 at or under `C`, kind 4 above), codec 0, no
    /// dictionary. Its group region is the packed table's page for page
    /// (the builder places by stored length), so its reads and admissions
    /// are the packed table's without the codec.
    Stored,
    /// The uncompressed store built from the same entries by `Table2Builder`: every value raw.
    Raw,
}

/// Key `i`'s value replaced: `raw` is written (and is the model's); `stored`, when given, is added
/// packed as is (no encoder, no 12.5% gate), else the packer decides as for any value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Override {
    pub i: u64,
    pub raw: Vec<u8>,
    pub stored: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct Spec {
    pub shape: Shape,
    pub layout: ValueLayout,
    pub dict: bool,
    /// `(i, plant)`: the `i`-th packed entry (in key order) is planted.
    pub plants: Vec<(usize, Plant)>,
    /// The packed store or one of its twins.
    pub twin: Twin,
    /// Values replaced.
    pub overrides: Vec<Override>,
}

impl Spec {
    pub fn new(shape: Shape, layout: ValueLayout, dict: bool) -> Spec {
        Spec {
            shape,
            layout,
            dict,
            plants: Vec::new(),
            twin: Twin::Packed,
            overrides: Vec::new(),
        }
    }

    pub fn plant(mut self, i: usize, p: Plant) -> Spec {
        self.plants.push((i, p));
        self
    }

    /// The same spec built as `twin`.
    pub fn twin(mut self, twin: Twin) -> Spec {
        self.twin = twin;
        self
    }

    /// Key `i` holds `raw`, added as `stored` when given.
    pub fn with_value(mut self, i: u64, raw: Vec<u8>, stored: Option<Vec<u8>>) -> Spec {
        assert!(
            !(self.shape == Shape::L0 && deleted(i)),
            "test bug: key {i} is deleted in the L0 shape"
        );
        self.overrides.retain(|o| o.i != i);
        self.overrides.push(Override { i, raw, stored });
        self
    }

    /// Key `i`'s value under this spec.
    pub fn value_of(&self, i: u64) -> Vec<u8> {
        self.overrides
            .iter()
            .find(|o| o.i == i)
            .map_or_else(|| value(i), |o| o.raw.clone())
    }

    pub fn name(&self) -> String {
        format!(
            "{:?} {} {}{}",
            self.shape,
            match self.layout {
                ValueLayout::Runs => "runs".to_owned(),
                ValueLayout::Interleaved { max_back } => format!("ilv{max_back}"),
            },
            if self.dict { "dict" } else { "no-dict" },
            if self.plants.is_empty() {
                String::new()
            } else {
                format!(" plants {:?}", self.plants)
            }
        ) + &match self.twin {
            Twin::Packed => String::new(),
            Twin::Stored => " (stored twin)".to_owned(),
            Twin::Raw => " (raw twin)".to_owned(),
        } + &if self.overrides.is_empty() {
            String::new()
        } else {
            format!(
                " overrides {:?}",
                self.overrides
                    .iter()
                    .map(|o| (o.i, o.raw.len(), o.stored.as_ref().map(Vec::len)))
                    .collect::<Vec<_>>()
            )
        }
    }
}

pub fn ilv4() -> ValueLayout {
    ValueLayout::Interleaved { max_back: 4 }
}

/// The four clean specs every "clean" test runs.
pub fn clean_specs() -> Vec<Spec> {
    vec![
        Spec::new(Shape::L0, ValueLayout::Runs, true),
        Spec::new(Shape::L0, ValueLayout::Runs, false),
        Spec::new(Shape::L0, ilv4(), true),
        Spec::new(Shape::L1, ValueLayout::Runs, true),
    ]
}

/// What one entry of the packed table holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Form {
    Tomb,
    Raw(Vec<u8>),
    Packed {
        raw: Vec<u8>,
        stored: Vec<u8>,
        plant: Option<Plant>,
    },
}

#[derive(Debug, Clone)]
pub struct Ent {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub form: Form,
}

impl Ent {
    pub fn is_packed(&self) -> bool {
        matches!(self.form, Form::Packed { .. })
    }

    /// A packed entry stored inline (kind 2): at most `C` stored bytes.
    pub fn is_kind2(&self) -> bool {
        matches!(&self.form, Form::Packed { stored, .. } if stored.len() <= C)
    }

    pub fn is_kind5(&self) -> bool {
        self.is_packed() && !self.is_kind2()
    }
}

/// A store holding one packed table.
#[derive(Debug, Clone)]
pub struct Fixture {
    pub fs: SimFs,
    pub spec: Spec,
    pub opts: Options,
    pub model: Model,
    /// The packed table's entries, in key order.
    pub ents: Vec<Ent>,
    /// The packed table, as rewritten.
    pub table: TableInfo,
    /// The other table (the `L0` shape's L1 underlay).
    pub other: Option<TableInfo>,
    /// The dictionary's decoder bytes (slot 1), when there is one.
    pub dict: Option<Vec<u8>>,
    /// The sum of `raw_len` over the packed entries, as written.
    pub packed_raw_bytes: u64,
}

impl Fixture {
    pub fn what(&self) -> String {
        self.spec.name()
    }

    pub fn packed(&self) -> Vec<&Ent> {
        self.ents.iter().filter(|e| e.is_packed()).collect()
    }

    pub fn raw_keys(&self) -> Vec<Vec<u8>> {
        self.ents
            .iter()
            .filter(|e| matches!(e.form, Form::Raw(_)))
            .map(|e| e.key.clone())
            .collect()
    }

    pub fn tomb_keys(&self) -> Vec<Vec<u8>> {
        self.ents
            .iter()
            .filter(|e| e.form == Form::Tomb)
            .map(|e| e.key.clone())
            .collect()
    }

    pub fn packed_keys(&self) -> Vec<Vec<u8>> {
        self.packed().iter().map(|e| e.key.clone()).collect()
    }

    /// The `i`-th packed entry.
    pub fn nth_packed(&self, i: usize) -> &Ent {
        self.packed()[i]
    }

    /// The first packed entry stored inline (kind 2) / out of line
    /// (kind 5), as an index into [`Fixture::packed`].
    pub fn first_kind2(&self) -> usize {
        self.packed()
            .iter()
            .position(|e| e.is_kind2())
            .expect("fixture: a kind 2 entry")
    }

    pub fn first_kind5(&self) -> usize {
        self.packed()
            .iter()
            .position(|e| e.is_kind5())
            .expect("fixture: a kind 5 entry")
    }

    /// The key page (logical page) whose value heap holds the stored
    /// bytes of the `i`-th packed entry, a kind 2 one.
    pub fn key_page_of_kind2(&self, i: usize) -> u32 {
        let e = self.nth_packed(i);
        let Form::Packed { stored, .. } = &e.form else {
            unreachable!()
        };
        assert!(e.is_kind2(), "test bug: entry {i} is not kind 2");
        key_pages(&self.table)
            .into_iter()
            .find(|&p| {
                let b = self.table.page(p);
                b.windows(stored.len()).any(|w| w == &stored[..])
            })
            .unwrap_or_else(|| panic!("{}: no key page holds packed entry {i}", self.what()))
    }

    pub fn dyn_fs(&self) -> Arc<dyn Fs> {
        verify_util::arc(&self.fs)
    }

    /// Opens the store under its options.
    pub fn open(&self) -> gluon_storage::Result<Db> {
        Db::open(self.dyn_fs(), verify_util::dir(), self.opts.clone())
    }

    #[track_caller]
    pub fn open_ok(&self) -> Db {
        self.open()
            .unwrap_or_else(|e| panic!("{}: open the packed store: {e}", self.what()))
    }
}

pub fn show(k: &[u8]) -> String {
    String::from_utf8_lossy(k).into_owned()
}

/// The key pages of a table (logical pages), from its footer's group
/// region and each key page's raw header, as `TableInfo::key_pages` walks
/// them on a runs table; on an ILV table, by the page type and the key
/// page header's layout byte.
pub fn key_pages(t: &TableInfo) -> Vec<u32> {
    // A sealed key page has trailer page_type 1 (data) and header byte 0
    // `layout` 0x02 with byte 1 `kind` 0; a value page is not sealed.
    (0..t.footer.group_pages)
        .filter(|&p| {
            let b = t.page(p);
            let seed = t.identity().seed();
            let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&b[..0xFF8], seed);
            sum == u64::from_le_bytes(b[0xFF8..0x1000].try_into().unwrap())
                && b[0] == 0x02
                && b[1] == 0
        })
        .collect()
}

/// The store's options: `Inline` background, compaction only when asked,
/// a 1 MiB block cache, no `RESERVE` file, `C` = 512.
pub fn opts(layout: ValueLayout) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.wal_segment_bytes = 4 << 20;
    o.table_bytes = 64 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o.inline_value_max = C as u32;
    o.value_layout = layout;
    o.compression.min_value_bytes = MIN_VALUE as u32;
    o
}

/// Builds the fixture of `spec` (see the module docs).
pub fn packed_store(spec: &Spec) -> Fixture {
    let what = spec.name();
    let fs = SimFs::new();
    let o = opts(spec.layout);
    let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o.clone())
        .unwrap_or_else(|e| panic!("{what}: fixture open: {e}"));
    let mut model = Model::new();
    if spec.shape == Shape::L0 {
        let mut b = WriteBatch::new();
        for i in 0..KEYS {
            b.put(&key(i), format!("old value {i}").as_bytes());
        }
        db.write(&b, true).expect("fixture: write old");
        db.flush().expect("fixture: flush old");
        db.compact_all().expect("fixture: compact old");
    }
    let mut b = WriteBatch::new();
    for i in 0..KEYS {
        if spec.shape == Shape::L0 && deleted(i) {
            b.delete(&key(i));
            model.insert(key(i), None);
        } else {
            let v = spec.value_of(i);
            b.put(&key(i), &v);
            model.insert(key(i), Some(v));
        }
    }
    db.write(&b, true).expect("fixture: write");
    db.flush().expect("fixture: flush");
    if spec.shape == Shape::L1 {
        db.compact_all().expect("fixture: compact");
    }
    db.close().expect("fixture: close");

    let ts = verify_util::sim_tables(&fs);
    let want_level = if spec.shape == Shape::L0 { 0 } else { 1 };
    let t = ts
        .iter()
        .find(|t| t.level == want_level)
        .cloned()
        .unwrap_or_else(|| panic!("{what}: fixture: no table at L{want_level}: {ts:?}"));
    assert_eq!(
        ts.len(),
        if spec.shape == Shape::L0 { 2 } else { 1 },
        "{what}: fixture: tables"
    );

    let forced: BTreeMap<Vec<u8>, Vec<u8>> = spec
        .overrides
        .iter()
        .filter_map(|o| o.stored.clone().map(|s| (key(o.i), s)))
        .collect();
    let src = dict_source();
    let rp = repack(
        &fs,
        &t,
        &RepackSpec {
            layout: spec.layout,
            dict_source: spec.dict.then_some(&src[..]),
            plants: &spec.plants,
            forced: &forced,
            twin: spec.twin,
        },
        &what,
    );
    assert_eq!(
        rp.ents.len() as u64,
        KEYS,
        "{what}: fixture: engine entries"
    );
    if spec.twin == Twin::Stored {
        for e in &rp.ents {
            if let Form::Raw(v) = &e.form {
                model.insert(e.key.clone(), Some(v.clone()));
            }
        }
    }
    install_tables(&fs, &[&rp]);

    let ts = verify_util::sim_tables(&fs);
    let table = ts
        .iter()
        .find(|x| x.meta.number == t.meta.number)
        .cloned()
        .expect("fixture: the packed table");
    let other = ts.iter().find(|x| x.meta.number != t.meta.number).cloned();
    let fx = Fixture {
        fs,
        spec: spec.clone(),
        opts: o,
        model,
        ents: rp.ents,
        table,
        other,
        dict: rp.dict,
        packed_raw_bytes: rp.packed_raw_bytes,
    };
    check_fixture(&fx);
    fx
}

/// How [`repack`] rewrites one table.
#[derive(Debug, Clone, Copy)]
pub struct RepackSpec<'a> {
    pub layout: ValueLayout,
    /// The dictionary's source bytes (`TableEncDict::from_bytes`); `None`:
    /// slot 0.
    pub dict_source: Option<&'a [u8]>,
    /// `(i, plant)`: the `i`-th packed entry (in key order) is planted.
    pub plants: &'a [(usize, Plant)],
    /// Keys whose stored bytes are given (added packed as is).
    pub forced: &'a BTreeMap<Vec<u8>, Vec<u8>>,
    pub twin: Twin,
}

/// What [`repack`] wrote.
#[derive(Debug, Clone)]
pub struct Repacked {
    /// The table's number.
    pub number: u64,
    /// Its entries, in key order: `Form::Packed` only under `Twin::Packed`
    /// (a twin's packed entries are `Form::Raw` of the stored bytes, or of
    /// the raw value).
    pub ents: Vec<Ent>,
    /// The new table's pages.
    pub pages: u64,
    pub footer: gluon_storage::table2::Footer,
    /// The dictionary's decoder bytes, when the table has one.
    pub dict: Option<Vec<u8>>,
    /// The sum of `raw_len` over the packed entries, as written.
    pub packed_raw_bytes: u64,
}

/// Reads table `t` (written raw by the engine) back entry by entry and writes it again through
/// `Table2Builder` with its packing calls, under the same identity (module docs): every value over
/// `MIN_VALUE` that the packer accepts is packed (or, for a twin, written as its twin says). The
/// manifest is not touched: see [`install_tables`].
pub fn repack(fs: &SimFs, t: &TableInfo, rs: &RepackSpec<'_>, what: &str) -> Repacked {
    // The engine's entries, in internal order.
    let arc = verify_util::arc(fs);
    let table = Table2::open(&arc, &t.path, t.pages(), t.identity())
        .unwrap_or_else(|e| panic!("{what}: fixture: open the engine's table: {e}"));
    let mut raw: Vec<(Vec<u8>, Seq, Option<Vec<u8>>)> = Vec::new();
    {
        let mut it = table.iter();
        while let Some(e) = it
            .next()
            .unwrap_or_else(|e| panic!("{what}: fixture: read the engine's table: {e}"))
        {
            let v = (e.kind != ValueKind::Tombstone).then(|| e.value.to_vec());
            raw.push((e.key.to_vec(), e.seq, v));
        }
    }
    drop(table);

    // Pack and rewrite.
    let enc = rs
        .dict_source
        .map(|s| TableEncDict::from_bytes(s).expect("fixture: dictionary"));
    let packs = rs.twin == Twin::Packed;
    let dict = enc
        .as_ref()
        .filter(|_| packs)
        .map(|d| d.as_bytes().to_vec());
    let f = &t.footer;
    let bopts = Table2Options {
        groups: BuilderConfig {
            inline_max: usize::from(f.inline_max),
            old_inline_max: usize::from(f.old_inline_max),
            value_layout: rs.layout,
            ..BuilderConfig::default()
        },
        filter_millibits_per_key: f.filter_millibits_per_key,
    };
    let mut builder = Table2Builder::new(MemSink::default(), bopts, t.identity())
        .unwrap_or_else(|e| panic!("{what}: fixture: builder: {e}"));
    if let Some(d) = &dict {
        builder
            .set_dictionary(d)
            .unwrap_or_else(|e| panic!("{what}: fixture: set_dictionary: {e}"));
    }
    let mut encoder = ValueEncoder::new().expect("fixture: encoder");
    let mut ents = Vec::new();
    let mut packed_raw_bytes = 0u64;
    let mut n_packed = 0usize;
    for (k, seq, v) in raw {
        let form = match v {
            None => {
                builder
                    .add(&k, seq, Kind::Tombstone, &[])
                    .unwrap_or_else(|e| panic!("{what}: fixture: add tombstone: {e}"));
                Form::Tomb
            }
            Some(v) => {
                let mut out = Vec::new();
                let packed = match rs.forced.get(&k) {
                    Some(s) => {
                        out = s.clone();
                        true
                    }
                    None => matches!(
                        encoder.pack(&v, enc.as_ref(), MIN_VALUE, &mut out),
                        Packed::Stored(_)
                    ),
                };
                if packed {
                    let plant = rs
                        .plants
                        .iter()
                        .find(|(i, _)| *i == n_packed)
                        .map(|(_, p)| *p);
                    n_packed += 1;
                    let stored = match plant {
                        None => out,
                        Some(p) => planted(&out, p),
                    };
                    match rs.twin {
                        Twin::Packed => {
                            packed_raw_bytes += v.len() as u64;
                            builder
                                .add_packed(&k, seq, &stored)
                                .unwrap_or_else(|e| panic!("{what}: fixture: add_packed: {e}"));
                            Form::Packed {
                                raw: v,
                                stored,
                                plant,
                            }
                        }
                        Twin::Stored => {
                            builder
                                .add(&k, seq, Kind::Value, &stored)
                                .unwrap_or_else(|e| panic!("{what}: fixture: add stored: {e}"));
                            Form::Raw(stored)
                        }
                        Twin::Raw => {
                            builder
                                .add(&k, seq, Kind::Value, &v)
                                .unwrap_or_else(|e| panic!("{what}: fixture: add: {e}"));
                            Form::Raw(v)
                        }
                    }
                } else {
                    builder
                        .add(&k, seq, Kind::Value, &v)
                        .unwrap_or_else(|e| panic!("{what}: fixture: add: {e}"));
                    Form::Raw(v)
                }
            }
        };
        ents.push(Ent { key: k, seq, form });
    }
    let (sink, meta) = builder
        .finish()
        .unwrap_or_else(|e| panic!("{what}: fixture: finish: {e}"));
    let pages = sink.pages;
    let footer = meta.footer;
    // The Plant::LenPlusOne entries count raw_len + 1 in the footer.
    let planted_extra = if packs {
        rs.plants
            .iter()
            .filter(|(_, p)| *p == Plant::LenPlusOne)
            .count() as u64
    } else {
        0
    };
    assert_eq!(
        footer.codec.packed_raw_bytes,
        packed_raw_bytes + planted_extra,
        "{what}: fixture: packed_raw_bytes"
    );
    verify_util::rewrite(&*arc, &t.path, pages.as_flattened());
    Repacked {
        number: t.meta.number,
        ents,
        pages: pages.len() as u64,
        footer,
        dict,
        packed_raw_bytes,
    }
}

/// Rewrites the manifest records of the repacked tables (size, seq range, entry count from each new
/// footer) in one forged manifest.
pub fn install_tables(fs: &SimFs, rps: &[&Repacked]) {
    let arc = verify_util::arc(fs);
    let mut st = verify_util::state(&arc, verify_util::dir());
    for level in st.levels.iter_mut() {
        for m in level.iter_mut() {
            if let Some(rp) = rps.iter().find(|r| r.number == m.number) {
                m.size = rp.pages * PAGE_SIZE as u64;
                m.min_seq = rp.footer.min_seq;
                m.max_seq = rp.footer.max_seq;
                m.entries = rp.footer.entries;
            }
        }
    }
    verify_util::install_manifest(&arc, verify_util::dir(), st);
}

/// The fixture's shape, loudly.
#[track_caller]
pub fn check_fixture(fx: &Fixture) {
    let what = fx.what();
    let f = &fx.table.footer;
    if fx.spec.twin != Twin::Packed {
        assert_eq!(f.codec.codec_mask, 0, "{what}: fixture: a twin is codec 0");
        assert!(
            f.codec.dicts.is_empty(),
            "{what}: fixture: a twin has no dictionary"
        );
        return;
    }
    assert_eq!(f.codec.codec_mask, 1 << 4, "{what}: fixture: codec_mask");
    assert_eq!(
        f.codec.dicts.len(),
        usize::from(fx.spec.dict),
        "{what}: fixture: dict_count"
    );
    let p = fx.packed();
    assert!(
        p.iter().filter(|e| e.is_kind2()).count() >= 3,
        "{what}: fixture: kind 2 entries"
    );
    assert!(
        p.iter().filter(|e| e.is_kind5()).count() >= 3,
        "{what}: fixture: kind 5 entries"
    );
    assert!(
        fx.ents
            .iter()
            .any(|e| matches!(&e.form, Form::Raw(v) if v.len() > C && v.len() <= 65_536)),
        "{what}: fixture: a raw value out of line"
    );
    assert!(
        fx.spec.overrides.iter().any(|o| o.i == LARGE_AT)
            || fx
                .ents
                .iter()
                .any(|e| matches!(&e.form, Form::Raw(v) if v.len() == LARGE_LEN)),
        "{what}: fixture: the large value"
    );
    if fx.spec.shape == Shape::L0 {
        assert!(!fx.tomb_keys().is_empty(), "{what}: fixture: tombstones");
    }
    let ilv = u32::from_le_bytes(
        fx.table.bytes[fx.table.bytes.len() - PAGE_SIZE + 0x0C..][..4]
            .try_into()
            .unwrap(),
    ) & 2
        != 0;
    assert_eq!(
        ilv,
        matches!(fx.spec.layout, ValueLayout::Interleaved { .. }),
        "{what}: fixture: ILV_TABLE"
    );
}

/// Canonical LEB128.
pub fn leb(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return out;
        }
        out.push(b | 0x80);
    }
}

/// A canonical varint at the start of `b`: (value, its length).
pub fn varint(b: &[u8]) -> (u64, usize) {
    let mut v = 0u64;
    for (i, &x) in b.iter().enumerate().take(10) {
        v |= u64::from(x & 0x7F) << (7 * i);
        if x & 0x80 == 0 {
            return (v, i + 1);
        }
    }
    panic!("test bug: no varint")
}

/// F6 planted on the `i`-th packed entry, a kind 2 one: its varint
/// rewritten (same width) to its stored length, so `raw_len` is not
/// greater than the stored length; the key page resealed. Done on the
/// closed store's file. Returns the key page.
pub fn plant_f6(fx: &Fixture, i: usize) -> u32 {
    let e = fx.nth_packed(i).clone();
    let Form::Packed { stored, .. } = &e.form else {
        unreachable!()
    };
    assert!(e.is_kind2(), "test bug: F6 is planted on a kind 2 entry");
    let (_, w) = varint(stored);
    let mut nv = leb(stored.len() as u64);
    assert_eq!(nv.len(), w, "test bug: the stored length's varint width");
    let mut bytes = fx.table.bytes.clone();
    let mut done = None;
    for p in key_pages(&fx.table) {
        let at = p as usize * PAGE_SIZE;
        let page = &mut bytes[at..at + PAGE_SIZE];
        if let Some(off) = page.windows(stored.len()).position(|x| x == &stored[..]) {
            page[off..off + w].copy_from_slice(&nv);
            verify_util::reseal(page, fx.table.identity().seed());
            done = Some(p);
            break;
        }
    }
    nv.clear();
    let p = done.unwrap_or_else(|| panic!("test bug: no key page holds packed entry {i}"));
    verify_util::rewrite(&*fx.dyn_fs(), &fx.table.path, &bytes);
    p
}

/// The dictionary region's first page (logical), from the footer.
pub fn dict_page(fx: &Fixture) -> u32 {
    let c = &fx.table.footer.codec;
    assert!(c.dict_pages > 0, "test bug: the fixture has no dictionary");
    c.dict_first
}

/// Rewrites byte `at` of the packed table's logical page `p` with `f`
/// (no reseal: a dictionary page has no trailer).
pub fn edit_byte(fx: &Fixture, p: u32, at: usize, f: impl FnOnce(u8) -> u8) {
    let mut bytes = fx.table.bytes.clone();
    let i = p as usize * PAGE_SIZE + at;
    bytes[i] = f(bytes[i]);
    verify_util::rewrite(&*fx.dyn_fs(), &fx.table.path, &bytes);
}

/// Rewrites the packed table's footer page with `f` applied, resealed.
pub fn edit_footer(fx: &Fixture, f: impl FnOnce(&mut [u8])) {
    let mut bytes = fx.table.bytes.clone();
    let n = bytes.len();
    let page = &mut bytes[n - PAGE_SIZE..];
    f(page);
    verify_util::reseal(page, fx.table.identity().seed());
    verify_util::rewrite(&*fx.dyn_fs(), &fx.table.path, &bytes);
}

pub fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

pub fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// The footer fields of FORMAT.md section 5.2.
pub const F_DICT_FIRST: usize = 0xE8;
pub const F_DICT_PAGES: usize = 0xEC;
pub const F_DICT_COUNT: usize = 0xF0;
pub const F_CODEC_MASK: usize = 0xF1;
pub const F_PACKED_RAW: usize = 0xF8;

/// Seeds: `GLUON_CC_SEED` replays one; otherwise `0..GLUON_CC_SEEDS`
/// (default `default`). Every failure names its seed.
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_CC_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_CC_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

/// A panic's text.
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_else(|| "<non-string panic>".to_owned())
}

/// Runs `f`, turning a panic into `Err` with its text.
pub fn no_panic<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| panic_text(p.as_ref()))
}

/// A get must never answer with a packed value's stored bytes, nor with a
/// wrong value: `Ok(model)`, or (`may_fail`) `Err(Corruption)`.
#[track_caller]
pub fn check_get(db: &Db, k: &[u8], want: Option<&Vec<u8>>, may_fail: bool, what: &str) {
    match no_panic(|| db.get(k)) {
        Err(p) => panic!("{what}: get {} panicked: {p}", show(k)),
        Ok(Ok(got)) => assert!(
            got.as_ref() == want,
            "{what}: get {}: a wrong value ({:?} B, want {:?} B)",
            show(k),
            got.as_ref().map(Vec::len),
            want.map(Vec::len)
        ),
        Ok(Err(gluon_storage::Error::Corruption(_))) if may_fail => {}
        Ok(Err(e)) => panic!("{what}: get {}: {e}", show(k)),
    }
}
