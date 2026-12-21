//! Shared support for slice 059's tests (`tests/verify_*.rs`,
//! `the design notes`): the fixture store, the
//! table and WAL layout read from the bytes, in-place rot, forged
//! manifests, and the named tests the canaries plant bugs under
//! ([`named`]).
//!
//! # The fixture ([`base`])
//!
//! One `SimFs` store, built once per test binary and forked per test, closed
//! cleanly:
//!
//! - **L1+:** 6,000 keys of 44 bytes, compacted with `compact_all` into
//!   tables of about 1 MiB (`table_bytes`): inline values (200 B), run
//!   values (3,000 B, every 40th key) and large values (70,000 B, keys
//!   `i % 997 == 13`: the large region, "value pages"). At least one table
//!   has an index of two levels or more.
//! - **L0:** a table with a range-delete section (keys 3,000..3,600
//!   rewritten, `[3,100, 3,120)` deleted), and a table without one (keys
//!   4,000..4,400 rewritten).
//! - **Memtable and live WAL:** keys 5,000..5,100 written with sync, and a
//!   range delete `[5,050, 5,060)`, replayed by every open.
//!
//! [`fixture_report`] checks every one of these properties, so a fixture
//! that drifts fails loudly, not silently.
//!
//! # Region names (spec §2.1 item 2, §3 test 3)
//!
//! The table v2 format (`table2.rs` module docs) has no on-disk fence and no
//! "trailer" section: the fence is built in memory from index level 0, and
//! the trailer is the common 24-byte trailer at `0xFE8..0x1000` of every
//! sealed page. So "fence" is index level 0's first page
//! ([`Region::Fence`]), "index run" an index page above level 0
//! ([`Region::IndexRun`]), "value page" a page of the large region
//! ([`Region::ValuePage`]), and "trailer" the footer page's trailer
//! ([`Region::Trailer`]).
//!
//! # Rot
//!
//! [`rot_in`] flips one bit inside a byte range of a file **in place**
//! (through `SimFs::rot`), so a store that holds the file open sees it, as
//! with rot on a real disk. Damage to what open reads (the footer, filter,
//! index and range-delete pages) must happen after open, or open fails
//! (POC point 1 holds only for the key, run and value pages); the region
//! tests rot every region after open, and the POC test rots a key page
//! before open, as the spec says.

#![allow(dead_code)]

pub mod named;

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, Rot, SimFs, SimRng};
use gluon_storage::manifest::{self, ManifestWriter, TableMeta, VersionState};
use gluon_storage::page::{ObjectIdentity, PAGE_SIZE, PageBuf};
use gluon_storage::table2::{Footer, PAGE_TYPE_FOOTER, parse_footer};
use gluon_storage::verify::{Problem, ProblemKind, VerifyReport};
use gluon_storage::{Db, Options, WriteBatch};

use crate::audit_util;

pub const DIR: &str = "/db";
pub const PAGE: u64 = PAGE_SIZE as u64;
/// The common trailer of a sealed page: `0xFE8..0x1000`.
pub const TRAILER: Range<u64> = 0xFE8..0x1000;
/// A key page header's `run_pages` (u16).
const H_RUN_PAGES: usize = 0x16;
/// A sealed page's trailer `page_type`.
const T_PAGE_TYPE: usize = 0xFF4;

pub fn dir() -> &'static Path {
    Path::new(DIR)
}

// ───────────────────────────── seeds ─────────────────────────────

/// `GLUON_VERIFY_SEED` replays one seed; otherwise `0..GLUON_VERIFY_SEEDS`
/// (default `default`). Every failure message names its seed.
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_VERIFY_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_VERIFY_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

// ───────────────────────────── options and data ─────────────────────────────

/// The fixture's options: `Inline` background (deterministic), a 1 MiB
/// block cache (the store is several times larger), no `RESERVE` file.
pub fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.wal_segment_bytes = 4 << 20;
    o.table_bytes = 1 << 20;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 16;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

pub fn ro_opts() -> Options {
    let mut o = opts();
    o.read_only = true;
    o
}

/// Key `i`: 44 bytes, ascending in `i`.
pub fn key(i: u64) -> Vec<u8> {
    let h = xxhash_rust::xxh3::xxh3_64_with_seed(&i.to_le_bytes(), 59);
    format!("key{i:08}-{h:016x}{:016x}", h.rotate_left(17)).into_bytes()
}

/// The value of key `i` written in round `round`: large (70,000 B) for
/// `i % 997 == 13` in round 0, run-sized (3,000 B) for every 40th key,
/// else 200 B inline.
pub fn val(i: u64, round: u64) -> Vec<u8> {
    let len = if round == 0 && i % 997 == 13 {
        70_000
    } else if i % 40 == 7 {
        3_000
    } else {
        200
    };
    fill(i.wrapping_mul(0x9E37) ^ round, len)
}

pub fn fill(seed: u64, len: usize) -> Vec<u8> {
    let mut r = SimRng::new(seed);
    let mut v = Vec::with_capacity(len + 8);
    while v.len() < len {
        v.extend_from_slice(&r.next_u64().to_le_bytes());
    }
    v.truncate(len);
    v
}

pub fn put_range(db: &Db, keys: Range<u64>, round: u64, sync: bool) {
    let mut b = WriteBatch::new();
    for i in keys {
        b.put(&key(i), &val(i, round));
        if b.len() >= 50 {
            db.write(&b, sync).expect("fixture: write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, sync).expect("fixture: write");
    }
}

pub fn arc(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

/// Builds the fixture store (see the module docs) in `dir` of `fs` and
/// closes it.
pub fn build_store(fs: Arc<dyn Fs>, dir: &Path) {
    let db = Db::open(fs, dir, opts()).expect("fixture: open");
    put_range(&db, 0..6_000, 0, false);
    db.delete_range(&key(1_000), Some(&key(1_010)))
        .expect("fixture: delete_range");
    db.flush().expect("fixture: flush");
    db.compact_all().expect("fixture: compact_all");
    put_range(&db, 3_000..3_600, 1, false);
    db.delete_range(&key(3_100), Some(&key(3_120)))
        .expect("fixture: delete_range");
    db.flush().expect("fixture: flush");
    put_range(&db, 4_000..4_400, 2, false);
    db.flush().expect("fixture: flush");
    put_range(&db, 5_000..5_100, 3, true);
    db.delete_range(&key(5_050), Some(&key(5_060)))
        .expect("fixture: delete_range");
    db.sync_wal().expect("fixture: sync_wal");
    db.close().expect("fixture: close");
}

/// The fixture store, built once per test binary (closed: every byte
/// synced).
pub fn base() -> &'static SimFs {
    static BASE: OnceLock<SimFs> = OnceLock::new();
    BASE.get_or_init(|| {
        let fs = SimFs::new();
        build_store(arc(&fs), dir());
        fs
    })
}

/// A private copy of the fixture.
pub fn fresh() -> SimFs {
    base().fork()
}

pub fn open(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(arc(fs), dir(), o)
}

#[track_caller]
pub fn open_rw(fs: &SimFs) -> Db {
    open(fs, opts()).unwrap_or_else(|e| panic!("open (read-write): {e}"))
}

#[track_caller]
pub fn open_ro(fs: &SimFs) -> Db {
    open(fs, ro_opts()).unwrap_or_else(|e| panic!("open (read-only): {e}"))
}

#[track_caller]
pub fn verify(db: &Db) -> VerifyReport {
    db.verify()
        .unwrap_or_else(|e| panic!("verify returned Err: {e}"))
}

// ───────────────────────────── tables ─────────────────────────────

/// One table of the current version, read from its bytes.
#[derive(Debug, Clone)]
pub struct TableInfo {
    pub level: usize,
    pub meta: TableMeta,
    /// `{number:016x}.gtb`.
    pub name: String,
    pub path: PathBuf,
    pub bytes: Vec<u8>,
    pub footer: Footer,
}

impl TableInfo {
    pub fn pages(&self) -> u32 {
        (self.bytes.len() / PAGE_SIZE) as u32
    }

    pub fn identity(&self) -> ObjectIdentity {
        identity(&self.meta)
    }

    pub fn page(&self, p: u32) -> PageBuf {
        let at = p as usize * PAGE_SIZE;
        self.bytes[at..at + PAGE_SIZE].try_into().expect("a page")
    }

    /// The key pages of the group region, with their `run_pages`, by
    /// walking `p + 1 + run_pages` over the raw headers.
    pub fn key_pages(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        let mut p = 0u32;
        while p < self.footer.group_pages {
            let at = p as usize * PAGE_SIZE + H_RUN_PAGES;
            let run = u32::from(u16::from_le_bytes([self.bytes[at], self.bytes[at + 1]]));
            out.push((p, run));
            p += 1 + run;
        }
        assert_eq!(
            out.len() as u32,
            self.footer.key_pages,
            "test bug: walking {} found {} key pages, the footer says {}",
            self.name,
            out.len(),
            self.footer.key_pages
        );
        out
    }

    pub fn filter_pages(&self) -> Range<u32> {
        let f = &self.footer;
        let n = u32::from(f.filter_planes) * f.filter_pages_per_plane;
        f.filter_first..f.filter_first + n
    }

    pub fn rd_pages(&self) -> Range<u32> {
        let first = self.filter_pages().end;
        first..first + self.footer.rd.map_or(0, |r| r.pages)
    }

    pub fn index_pages(&self) -> Range<u32> {
        let f = &self.footer;
        f.index_first..f.index_first + f.index_pages
    }

    pub fn large_pages(&self) -> Range<u32> {
        let f = &self.footer;
        f.large_first..f.large_first + f.large_pages
    }

    pub fn footer_page(&self) -> u32 {
        self.pages() - 1
    }

    pub fn has_runs(&self) -> bool {
        self.footer.group_pages > self.footer.key_pages
    }
}

pub fn identity(m: &TableMeta) -> ObjectIdentity {
    ObjectIdentity {
        store_uuid: m.store_uuid,
        origin_shard: m.origin_shard,
        object_id: m.number,
        nonce: m.nonce,
    }
}

pub fn table_name(number: u64) -> String {
    format!("{number:016x}.gtb")
}

#[track_caller]
pub fn state(fs: &Arc<dyn Fs>, dir: &Path) -> VersionState {
    manifest::recover(fs, dir).unwrap_or_else(|e| panic!("test: manifest recover: {e}"))
}

/// Every table of the version `dir`'s manifest records, level by level,
/// with its bytes and its parsed footer.
#[track_caller]
pub fn tables(fs: &Arc<dyn Fs>, dir: &Path) -> Vec<TableInfo> {
    let st = state(fs, dir);
    let mut out = Vec::new();
    for (level, metas) in st.levels.iter().enumerate() {
        for m in metas {
            let name = table_name(m.number);
            let path = dir.join(&name);
            let bytes = fs
                .read_all(&path)
                .unwrap_or_else(|e| panic!("test: read {name}: {e}"));
            assert!(
                !bytes.is_empty() && bytes.len().is_multiple_of(PAGE_SIZE),
                "test: {name} is {} B, not whole pages",
                bytes.len()
            );
            let pages = (bytes.len() / PAGE_SIZE) as u32;
            let last: PageBuf = bytes[bytes.len() - PAGE_SIZE..].try_into().unwrap();
            let footer = parse_footer(&last, pages, &identity(m))
                .unwrap_or_else(|e| panic!("test: footer of {name}: {e}"));
            out.push(TableInfo {
                level,
                meta: m.clone(),
                name,
                path,
                bytes,
                footer,
            });
        }
    }
    out
}

pub fn sim_tables(fs: &SimFs) -> Vec<TableInfo> {
    tables(&arc(fs), dir())
}

/// The first table `pred` accepts, deepest levels last (L0 first).
#[track_caller]
pub fn table_where(ts: &[TableInfo], what: &str, pred: impl Fn(&TableInfo) -> bool) -> TableInfo {
    ts.iter()
        .find(|t| pred(t))
        .cloned()
        .unwrap_or_else(|| panic!("test bug: the fixture has no table with {what}"))
}

/// A key page of `t` near `frac` of its group region, with no run pages,
/// not the first or last key page.
pub fn key_page_near(t: &TableInfo, frac: f64) -> u32 {
    let kp = t.key_pages();
    assert!(
        kp.len() >= 3,
        "test bug: {} has {} key pages",
        t.name,
        kp.len()
    );
    let want = (f64::from(t.footer.group_pages) * frac) as u32;
    kp[1..kp.len() - 1]
        .iter()
        .filter(|(_, run)| *run == 0)
        .min_by_key(|(p, _)| p.abs_diff(want))
        .map(|(p, _)| *p)
        .unwrap_or_else(|| panic!("test bug: {} has no key page without runs", t.name))
}

// ───────────────────────────── WAL ─────────────────────────────

/// The live WAL chain: the `.log` segments at or above the manifest's
/// `log_number`, ascending, with their bytes.
pub fn live_segments(fs: &Arc<dyn Fs>, dir: &Path) -> Vec<(String, Vec<u8>)> {
    let floor = state(fs, dir).log_number;
    let wal = dir.join("wal");
    let mut segs: Vec<(u64, String)> = fs
        .list(&wal)
        .unwrap_or_default()
        .into_iter()
        .filter(|n| n.len() == 20 && n.ends_with(".log"))
        .filter_map(|n| u64::from_str_radix(&n[..16], 16).ok().map(|x| (x, n)))
        .filter(|(x, _)| *x >= floor)
        .collect();
    segs.sort();
    segs.into_iter()
        .map(|(_, n)| {
            let b = fs.read_all(&wal.join(&n)).expect("test: read a segment");
            (n, b)
        })
        .collect()
}

pub fn wal_records(seg: &[u8]) -> Vec<(usize, usize)> {
    audit_util::wal_records(seg)
}

// ───────────────────────────── rot ─────────────────────────────

/// Flips one bit of one byte of `path` at an offset in `range`, in place
/// (`SimFs::rot`, so an open handle sees it): searches for the seed whose
/// draw lands in `range` (rot draws the file among one, then the offset
/// below the synced length, then the bit) and checks that rot flipped
/// there.
#[track_caller]
pub fn rot_in(fs: &SimFs, path: &Path, range: Range<u64>) -> Rot {
    let synced = fs
        .synced_len(path)
        .unwrap_or_else(|| panic!("test bug: no file {}", path.display()));
    assert!(
        range.start < range.end && range.end <= synced,
        "test bug: rot range {range:?} outside the {synced} synced bytes of {}",
        path.display()
    );
    for s in 0..10_000_000u64 {
        let mut r = SimRng::new(s);
        r.below(1);
        let off = r.below(synced);
        if range.contains(&off) {
            let rot = fs
                .rot(&mut SimRng::new(s), |p| p == path)
                .expect("test bug: rot found no file");
            assert_eq!(
                (rot.path.as_path(), rot.offset),
                (path, off),
                "test bug: SimFs::rot no longer draws file, offset, bit in that order"
            );
            return rot;
        }
    }
    panic!("test bug: no rot seed lands in {range:?}")
}

/// Bytes `[p × 4096 + lo, p × 4096 + hi)` of a table: a range inside page `p`.
pub fn in_page(p: u32, lo: u64, hi: u64) -> Range<u64> {
    let at = u64::from(p) * PAGE;
    at + lo..at + hi
}

/// Rewrites `path` on `fs` with `bytes`, durably (a new file under the old
/// name, as `durability_audit_f3` does).
pub fn rewrite(fs: &dyn Fs, path: &Path, bytes: &[u8]) {
    fs.remove(path).expect("test: remove");
    let mut f = fs.create(path).expect("test: create");
    f.append(bytes).expect("test: append");
    f.sync().expect("test: sync");
    drop(f);
    fs.sync_dir(path.parent().expect("a parent"))
        .expect("test: sync_dir");
}

/// Rewrites the trailer checksum of a sealed page under `seed`.
pub fn reseal(b: &mut [u8], seed: u64) {
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&b[..0xFF8], seed);
    b[0xFF8..0x1000].copy_from_slice(&sum.to_le_bytes());
}

// ───────────────────────────── manifests ─────────────────────────────

/// Writes `st` as a new manifest of the (closed) store in `dir` and
/// installs it through `CURRENT` (`ManifestWriter::create`).
#[track_caller]
pub fn install_manifest(fs: &Arc<dyn Fs>, dir: &Path, mut st: VersionState) {
    let number = st.next_file;
    st.next_file += 1;
    ManifestWriter::create(fs, dir, number, &st)
        .unwrap_or_else(|e| panic!("test: forged manifest: {e}"));
}

// ───────────────────────────── reports ─────────────────────────────

pub fn kinds(r: &VerifyReport) -> Vec<ProblemKind> {
    r.problems.iter().map(|p| p.kind).collect()
}

/// The problems whose file is `name` (the report may give a path: the
/// match is on the end).
pub fn of<'a>(r: &'a VerifyReport, name: &str) -> Vec<&'a Problem> {
    r.problems
        .iter()
        .filter(|p| p.file.ends_with(name))
        .collect()
}

/// A short description of a report, for failure messages.
pub fn show(r: &VerifyReport) -> String {
    let mut s = format!(
        "tables {} pages {} bytes {} wal {}/{} lost {:?} orphans {:?} problems_total {} problems {}:",
        r.tables,
        r.pages,
        r.bytes_read,
        r.wal_segments,
        r.wal_records,
        r.lost,
        r.orphans,
        r.problems_total,
        r.problems.len()
    );
    for p in r.problems.iter().take(12) {
        s.push_str(&format!(
            "\n  {:?} {} @{:?}: {}",
            p.kind, p.file, p.offset, p.detail
        ));
    }
    if r.problems.len() > 12 {
        s.push_str("\n  ...");
    }
    s
}

/// Asserts that `r` reports a problem of `kind` for `name`, and none for
/// any other file.
#[track_caller]
pub fn assert_detected(r: &VerifyReport, name: &str, kind: ProblemKind, what: &str) {
    let mine = of(r, name);
    assert!(
        mine.iter().any(|p| p.kind == kind),
        "{what}: no {kind:?} problem for {name}; {}",
        show(r)
    );
    let others: Vec<&Problem> = r
        .problems
        .iter()
        .filter(|p| !p.file.ends_with(name))
        .collect();
    assert!(
        others.is_empty(),
        "{what}: problems for files other than {name}: {others:?}; {}",
        show(r)
    );
    assert!(
        !r.is_clean(),
        "{what}: is_clean() with problems; {}",
        show(r)
    );
    assert!(
        r.problems_total >= r.problems.len() as u64,
        "{what}: problems_total below the list; {}",
        show(r)
    );
}

// ───────────────────────────── the fixture's shape ─────────────────────────────

/// Checks the fixture has every region the tests need (module docs), on
/// an open store over `fs`; panics naming what is missing.
pub fn fixture_report(fs: &SimFs, db: &Db) {
    let ts = sim_tables(fs);
    let shape = db.shape();
    let l0 = shape.tables.first().copied().unwrap_or(0);
    let deeper: usize = shape.tables.iter().skip(1).sum();
    assert!(l0 >= 2, "fixture: L0 holds {l0} tables, want 2; {shape:?}");
    assert!(
        deeper >= 2,
        "fixture: L1+ holds {deeper} tables, want 2; {shape:?}"
    );
    assert_eq!(
        ts.len(),
        l0 + deeper,
        "fixture: manifest and shape disagree"
    );
    assert!(
        ts.iter().any(|t| t.footer.rd.is_some()),
        "fixture: no table with a range-delete section"
    );
    assert!(
        ts.iter().any(|t| t.level == 0 && t.footer.rd.is_none()),
        "fixture: no L0 table without range deletes"
    );
    assert!(
        ts.iter().any(|t| t.footer.large_pages > 0),
        "fixture: no table with a large region"
    );
    assert!(
        ts.iter().any(TableInfo::has_runs),
        "fixture: no table with run pages"
    );
    assert!(
        ts.iter().any(|t| t.footer.index_levels >= 2),
        "fixture: no table with two index levels"
    );
    for t in &ts {
        assert_eq!(
            t.page(t.footer_page())[T_PAGE_TYPE],
            PAGE_TYPE_FOOTER,
            "fixture: {} footer page type",
            t.name
        );
    }
    let rd = db.range_del_stats();
    assert!(
        rd.memtables.first().is_some_and(|&b| b > 0) || rd.mem_flag,
        "fixture: no range delete in the memtable: {rd:?}"
    );
    let segs = live_segments(&arc(fs), dir());
    let records: usize = segs.iter().map(|(_, b)| wal_records(b).len()).sum();
    assert!(
        records >= 3,
        "fixture: the live WAL holds {records} records"
    );
}

/// Every file under `root` with its bytes, and every directory: what
/// "the directory listing and a hash of every file" compare.
pub fn image(fs: &dyn Fs, root: &Path) -> (BTreeMap<PathBuf, u64>, Vec<PathBuf>) {
    let files = audit_util::tree(fs, root)
        .into_iter()
        .map(|(p, b)| (p, xxhash_rust::xxh3::xxh3_64(&b) ^ b.len() as u64))
        .collect::<BTreeMap<_, _>>();
    let mut dirs = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(names) = fs.list(&d) else { continue };
        dirs.push(d.clone());
        for n in names {
            let p = d.join(&n);
            if !files.contains_key(&p) {
                stack.push(p);
            }
        }
    }
    dirs.sort();
    (files, dirs)
}
