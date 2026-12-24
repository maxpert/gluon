//! Shared helpers for the `tests/compact_all_*.rs` tests: `Db::compact_all`, a full manual
//! compaction to the deepest level.
//!
//! Test files that use this module also declare `mod flush_drop_util;`
//! (the version history and table readers) and `mod bg_util;`.
//!
//! # What `compact_all` must leave
//!
//! It flushes every memtable, then runs one compaction of every table into D,
//! the deepest non-empty level after the flush (L1 if only L0 holds tables).
//! Where one merge cannot do (`tests/compact_all_once.rs`), it goes level by
//! level: for each L from 0 to D − 1, every table of L plus every table of L+1
//! into L+1. Each compaction applies the ordinary drop rule at the oldest
//! readable seq, with `bottom` = nothing below the output.
//!
//! The only merge, or the last step, takes every version that is left into D,
//! with `bottom` true. So, with no write during the call, D ends up holding
//! exactly [`surviving`]`(history, oldest)`: per user key, every version
//! above `oldest`, and the newest at or below it unless that is a
//! tombstone. Earlier flushes and compactions dropped only versions this
//! rule drops too: `oldest` never decreases (a snapshot takes the current
//! `visible`), and the rule is idempotent.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::bg_util::{Ev, is_manifest, is_table};
use crate::flush_drop_util::{History, V, manifest, show, table_entries};
use gluon_storage::db::LsmShape;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::Seq;
use gluon_storage::manifest::TableMeta;

pub const DIR: &str = "/db";

pub fn dir() -> &'static Path {
    Path::new(DIR)
}

/// The versions a bottom-level merge of every version in `h` keeps at
/// `oldest`, in table order (key ascending, seq descending).
pub fn surviving(h: &History, oldest: Seq) -> Vec<V> {
    let mut out = Vec::new();
    for (k, vs) in &h.keys {
        let mut seen_old = false;
        for (s, v) in vs.iter().rev() {
            let keep = if *s > oldest {
                true
            } else if !seen_old {
                seen_old = true;
                v.is_some()
            } else {
                false
            };
            if keep {
                out.push(V {
                    key: k.clone(),
                    seq: *s,
                    value: v.clone(),
                });
            }
        }
    }
    out
}

/// The non-empty levels of a shape.
pub fn non_empty(s: &LsmShape) -> Vec<usize> {
    s.tables
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, _)| i)
        .collect()
}

/// D for a store about to be fully compacted: the deepest non-empty level,
/// or L1 if only L0 holds tables. `None` if no level holds a table.
/// `pending_flush` counts a non-empty memtable, which the call flushes to
/// L0 first.
pub fn target_level(s: &LsmShape, pending_flush: bool) -> Option<usize> {
    let deepest = non_empty(s).last().copied();
    match deepest {
        Some(0) => Some(1),
        Some(d) => Some(d),
        None if pending_flush => Some(1),
        None => None,
    }
}

/// Every table number in the manifest, per level.
pub fn numbers_by_level(fs: &Arc<dyn Fs>) -> Vec<Vec<u64>> {
    manifest(fs, dir())
        .levels
        .iter()
        .map(|l| l.iter().map(|m| m.number).collect())
        .collect()
}

pub fn all_numbers(fs: &Arc<dyn Fs>) -> BTreeSet<u64> {
    numbers_by_level(fs).into_iter().flatten().collect()
}

/// Table files (`*.gtb`) in the store directory, by number.
pub fn table_file_numbers(fs: &dyn Fs) -> BTreeSet<u64> {
    fs.list(dir())
        .expect("list store dir")
        .into_iter()
        .filter_map(|n| n.strip_suffix(".gtb").map(str::to_owned))
        .map(|n| u64::from_str_radix(&n, 16).unwrap_or_else(|_| panic!("table name {n}")))
        .collect()
}

/// Every file in the store directory and the WAL directory, with its
/// bytes.
pub fn all_files(fs: &Arc<dyn Fs>) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    for d in [dir().to_path_buf(), dir().join("wal")] {
        let Ok(names) = fs.list(&d) else { continue };
        for n in names {
            if d == dir() && n == "wal" {
                continue;
            }
            let p = d.join(&n);
            out.push((p.clone(), crate::flush_drop_util::file_bytes(fs, &p)));
        }
    }
    out.sort();
    out
}

/// The entries of level `level`'s tables, in level order, and the tables'
/// metas.
pub fn level_entries(fs: &Arc<dyn Fs>, level: usize) -> (Vec<V>, Vec<TableMeta>) {
    let st = manifest(fs, dir());
    let metas = st.levels.get(level).cloned().unwrap_or_default();
    let mut out = Vec::new();
    for m in &metas {
        out.extend(table_entries(fs, dir(), m.number));
    }
    (out, metas)
}

/// Checks that the level's tables are sorted by key and do not overlap,
/// strictly: one user key's versions never span two tables of a level.
pub fn check_sorted_disjoint(metas: &[TableMeta], ctx: &str) {
    for w in metas.windows(2) {
        assert!(
            w[0].largest < w[1].smallest,
            "{ctx}: tables {} [{} .. {}] and {} [{} .. {}] of one level overlap or are out of \
             order",
            w[0].number,
            show(&w[0].smallest),
            show(&w[0].largest),
            w[1].number,
            show(&w[1].smallest),
            show(&w[1].largest)
        );
    }
}

/// Compares a level's entries to the expected versions; panics with the
/// first difference.
pub fn check_entries(got: &[V], want: &[V], ctx: &str) {
    if got == want {
        return;
    }
    let kind = |v: &V| {
        if v.value.is_some() {
            "value"
        } else {
            "tombstone"
        }
    };
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            panic!(
                "{ctx}: level entries differ from the surviving versions at {i}: got {}@{} ({}), \
                 want {}@{} ({}); {} entries, want {}",
                show(&g.key),
                g.seq,
                kind(g),
                show(&w.key),
                w.seq,
                kind(w),
                got.len(),
                want.len()
            );
        }
    }
    let extra = if got.len() > want.len() {
        format!(
            "first extra: {}@{} ({})",
            show(&got[want.len()].key),
            got[want.len()].seq,
            kind(&got[want.len()])
        )
    } else {
        format!(
            "first missing: {}@{} ({})",
            show(&want[got.len()].key),
            want[got.len()].seq,
            kind(&want[got.len()])
        )
    };
    panic!(
        "{ctx}: level holds {} entries, the surviving versions are {}; {extra}",
        got.len(),
        want.len()
    );
}

/// The full post-condition of a `compact_all` with no write during it and
/// nothing run after it: tables only in level `d`, holding exactly
/// [`surviving`]`(h, oldest)`, sorted and disjoint; the shape's entry count
/// agrees; every table file on disk is in the manifest.
pub fn check_one_level(
    shape: &LsmShape,
    fs: &Arc<dyn Fs>,
    raw: &dyn Fs,
    d: usize,
    h: &History,
    oldest: Seq,
    ctx: &str,
) {
    let want = surviving(h, oldest);
    assert_eq!(shape.imms, 0, "{ctx}: a sealed memtable is left: {shape:?}");
    for (i, n) in shape.tables.iter().enumerate() {
        if i != d {
            assert_eq!(
                *n, 0,
                "{ctx}: level {i} holds tables after compact_all, want only L{d}: {shape:?}"
            );
        }
    }
    if want.is_empty() {
        assert!(
            shape.tables.iter().all(|n| *n == 0),
            "{ctx}: every version was droppable, yet tables remain: {shape:?}"
        );
    } else {
        assert!(
            shape.tables.get(d).copied().unwrap_or(0) > 0,
            "{ctx}: L{d} is empty after compact_all, want the surviving versions there: {shape:?}"
        );
        assert_eq!(
            shape.entries.get(d).copied().unwrap_or(0),
            want.len() as u64,
            "{ctx}: L{d}'s entry count is not the model's surviving versions (oldest {oldest}): \
             {shape:?}"
        );
    }
    let (got, metas) = level_entries(fs, d);
    check_sorted_disjoint(&metas, ctx);
    check_entries(&got, &want, &format!("{ctx}: L{d}"));
    let in_manifest = all_numbers(fs);
    let on_disk = table_file_numbers(raw);
    assert_eq!(
        on_disk, in_manifest,
        "{ctx}: table files on disk are not the manifest's tables (inputs left behind?)"
    );
}

/// A fresh store file system and its `Arc<dyn Fs>` view.
pub fn sim() -> (SimFs, Arc<dyn Fs>) {
    let s = SimFs::new();
    let a: Arc<dyn Fs> = Arc::new(s.clone());
    (s, a)
}

/// `n` keys `k0000`.. plus the edge keys: empty, `00`, `FF`, eight `FF`, and
/// a 300-byte run of `FF`, in no particular order.
pub fn keys(n: usize) -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = (0..n).map(|i| format!("k{i:04}").into_bytes()).collect();
    u.extend([
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![0xFF; 300],
    ]);
    u
}

// ---------------------------------------------------------------------------
// Phases of a `compact_all`, as a `HookFs` hook sees them

/// A point inside one manifest-edit phase of a `compact_all` (its flush, or
/// one of its compaction steps). Phase `e` is the span before the `e`-th
/// manifest sync (0-based) since the hook was armed; the points after the
/// edit fall in the span right after that sync.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Point {
    /// The k-th append (0-based) to a table during the phase: mid-merge.
    OutputAppend(u64),
    /// The first table sync of the phase: an output fully written.
    OutputSync,
    /// The store directory sync after the phase created a table.
    DirSync,
    /// The manifest append of the phase's edit: before the edit.
    EditAppend,
    /// The manifest sync of the phase's edit: written, not synced.
    EditSync,
    /// The first table removal after the edit: after the edit.
    FirstRemove,
    /// The k-th table removal (k >= 1) after the edit: while inputs are
    /// deleted.
    Remove(u64),
    /// The store directory sync after the removals.
    RemoveDirSync,
}

impl Point {
    /// Whether the point comes after the phase's edit is durable.
    pub fn after_edit(self) -> bool {
        matches!(
            self,
            Point::FirstRemove | Point::Remove(_) | Point::RemoveDirSync
        )
    }

    /// Whether the point comes before the phase's edit is written.
    pub fn before_edit(self) -> bool {
        matches!(
            self,
            Point::OutputAppend(_) | Point::OutputSync | Point::DirSync | Point::EditAppend
        )
    }
}

pub fn ev_name(ev: &Ev<'_>) -> &'static str {
    match ev {
        Ev::Create(_) => "create",
        Ev::Append { .. } => "append",
        Ev::Sync(_) => "sync",
        Ev::Open(_) => "open",
        Ev::Read { .. } => "read",
        Ev::Rename(..) => "rename",
        Ev::Remove(_) => "remove",
        Ev::SyncDir(_) => "sync_dir",
        Ev::SyncFile(_) => "sync_file",
    }
}

/// The table number in a table path.
pub fn table_number(p: &Path) -> u64 {
    let n = p
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".gtb"))
        .unwrap_or_else(|| panic!("not a table path: {}", p.display()));
    // A table is created as `build-{number}.gtb`.
    let n = n.strip_prefix("build-").unwrap_or(n);
    u64::from_str_radix(n, 16).unwrap_or_else(|_| panic!("table name {n}"))
}

/// One logged event: the phase it fell in, its name, its path.
pub type LogEntry = (u64, &'static str, PathBuf);

/// A log for a failure message: runs of one event on one file collapsed
/// (`append x36 /db/...gtb`).
pub fn show_log<'a>(log: impl IntoIterator<Item = &'a LogEntry>) -> String {
    let mut out: Vec<(u64, &'static str, &'a Path, usize)> = Vec::new();
    for (ph, k, p) in log {
        match out.last_mut() {
            Some(last) if last.0 == *ph && last.1 == *k && last.2 == p.as_path() => last.3 += 1,
            _ => out.push((*ph, k, p.as_path(), 1)),
        }
    }
    out.iter()
        .map(|(ph, k, p, n)| {
            let file = p.file_name().and_then(|f| f.to_str()).unwrap_or("?");
            if *n > 1 {
                format!("[{ph}] {k} x{n} {file}")
            } else {
                format!("[{ph}] {k} {file}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Counts manifest edits and table operations per phase; see [`Point`].
/// Reads are not logged.
#[derive(Debug, Default, Clone)]
pub struct Phases {
    /// Manifest syncs seen so far: the current phase.
    pub edits: u64,
    creates: u64,
    appends: u64,
    removes: u64,
    pub log: Vec<LogEntry>,
}

impl Phases {
    /// Records `ev` and returns whether it is point `aim.1` of phase
    /// `aim.0`.
    pub fn on(&mut self, ev: &Ev<'_>, aim: Option<(u64, Point)>) -> bool {
        if !matches!(ev, Ev::Read { .. }) {
            self.log
                .push((self.edits, ev_name(ev), ev.path().to_path_buf()));
        }
        let hit = aim.is_some_and(|(e, p)| self.hit(e, p, ev));
        match ev {
            Ev::Create(p) if is_table(p) => self.creates += 1,
            Ev::Append { path, .. } if is_table(path) => self.appends += 1,
            Ev::Remove(p) if is_table(p) => self.removes += 1,
            Ev::Sync(p) if is_manifest(p) => {
                self.edits += 1;
                self.creates = 0;
                self.appends = 0;
                self.removes = 0;
            }
            _ => {}
        }
        hit
    }

    fn hit(&self, e: u64, p: Point, ev: &Ev<'_>) -> bool {
        let pre = self.edits == e;
        let post = self.edits == e + 1;
        let store_dir_sync = matches!(ev, Ev::SyncDir(d) if *d == dir());
        let table_remove = matches!(ev, Ev::Remove(p) if is_table(p));
        match p {
            Point::OutputAppend(k) => {
                pre && matches!(ev, Ev::Append { path, .. } if is_table(path)) && self.appends == k
            }
            Point::OutputSync => pre && matches!(ev, Ev::Sync(p) if is_table(p)),
            Point::DirSync => pre && self.creates > 0 && store_dir_sync,
            Point::EditAppend => pre && matches!(ev, Ev::Append { path, .. } if is_manifest(path)),
            Point::EditSync => pre && matches!(ev, Ev::Sync(p) if is_manifest(p)),
            Point::FirstRemove => post && self.removes == 0 && table_remove,
            Point::Remove(k) => post && self.removes == k && table_remove,
            Point::RemoveDirSync => post && self.removes > 0 && store_dir_sync,
        }
    }

    /// Tables created during phase `e`, in order.
    pub fn created_in(&self, e: u64) -> Vec<u64> {
        self.log
            .iter()
            .filter(|(p, k, path)| *p == e && *k == "create" && is_table(path))
            .map(|(_, _, path)| table_number(path))
            .collect()
    }

    /// Tables removed during phase `e`, in order.
    pub fn removed_in(&self, e: u64) -> Vec<u64> {
        self.log
            .iter()
            .filter(|(p, k, path)| *p == e && *k == "remove" && is_table(path))
            .map(|(_, _, path)| table_number(path))
            .collect()
    }

    /// Checks the durability order for the edit of phase `e`, from the log up to the point reached:
    /// every table the phase created was synced, and then the store directory, before the manifest
    /// append; no table was removed once the phase had created its first table and before its edit
    /// was synced. (A phase opens with the previous step's removals, which follow that step's
    /// synced edit.)
    pub fn check_rule_3(&self, e: u64, ctx: &str) {
        let phase: Vec<&LogEntry> = self.log.iter().filter(|(p, _, _)| *p == e).collect();
        let first_create = phase
            .iter()
            .position(|(_, k, p)| *k == "create" && is_table(p))
            .unwrap_or(phase.len());
        for (i, (_, k, p)) in phase.iter().enumerate().skip(first_create) {
            if *k == "remove" && is_table(p) {
                panic!(
                    "{ctx}: table {} removed in phase {e} before the phase's edit was synced \
                     (event {i}): {}",
                    p.display(),
                    show_log(phase.iter().copied())
                );
            }
        }
        let Some(edit) = phase
            .iter()
            .position(|(_, k, p)| *k == "append" && is_manifest(p))
        else {
            return;
        };
        for (i, (_, k, p)) in phase[..edit].iter().enumerate() {
            if *k == "create" && is_table(p) {
                let synced = phase[i..edit]
                    .iter()
                    .position(|(_, k2, p2)| *k2 == "sync" && p2 == p)
                    .map(|j| i + j)
                    .unwrap_or_else(|| {
                        panic!(
                            "{ctx}: output {} of phase {e} not synced before the manifest edit: \
                             {}",
                            p.display(),
                            show_log(phase.iter().copied())
                        )
                    });
                let dir_synced = phase[synced..edit]
                    .iter()
                    .any(|(_, k2, p2)| *k2 == "sync_dir" && p2.as_path() == dir());
                assert!(
                    dir_synced,
                    "{ctx}: the store directory was not synced between output {}'s sync and the \
                     edit of phase {e}: {}",
                    p.display(),
                    show_log(phase.iter().copied())
                );
            }
        }
    }
}
