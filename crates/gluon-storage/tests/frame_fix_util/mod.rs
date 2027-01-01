//! Tables of frames to damage: their files, the places of their parts, and what a
//! repair must keep of them. For `tests/frame_verify.rs` and
//! `tests/frame_repair.rs`.

#![allow(dead_code)]

#[path = "../frame_store_util/mod.rs"]
pub mod store;

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::compress::CompressionOptions;
use gluon_storage::fs::{Fs, ReadableFile, SimFs};
use gluon_storage::manifest::{self, TableMeta};
use gluon_storage::page::ObjectIdentity;
use gluon_storage::repair::KeyRange;
use gluon_storage::table::{self, Footer};
use gluon_storage::{Db, Options};

pub use store::{DIR, FrameInfo, Model, Store, frames_in, key, mix, options, value};

pub const PAGE: usize = 4096;

pub fn dir() -> &'static Path {
    Path::new(DIR)
}

pub fn arc(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

/// A table of a closed store.
#[derive(Debug, Clone)]
pub struct Table {
    pub meta: TableMeta,
    pub name: String,
    pub path: PathBuf,
    pub footer: Footer,
    pub bytes: Vec<u8>,
    pub frames: Vec<FrameInfo>,
}

pub fn id_of(m: &TableMeta) -> ObjectIdentity {
    ObjectIdentity {
        store_uuid: m.store_uuid,
        origin_shard: m.origin_shard,
        object_id: m.number,
        nonce: m.nonce,
    }
}

pub fn metas(fs: &SimFs) -> Vec<TableMeta> {
    let st = manifest::recover(&arc(fs), dir()).unwrap();
    st.levels.into_iter().flatten().collect()
}

/// The tables of the store, which all hold frames; the newest first.
pub fn tables(fs: &SimFs) -> Vec<Table> {
    let of = |meta: TableMeta| {
        let name = format!("{:016x}.gtb", meta.number);
        let path = dir().join(&name);
        let bytes = fs.read_all(&path).unwrap();
        let file: Arc<dyn ReadableFile> = fs.open(&path).unwrap();
        let t = table::Table::open(file, (bytes.len() / PAGE) as u32, &id_of(&meta)).unwrap();
        Table {
            name,
            path,
            footer: t.footer().clone(),
            frames: frames_in(&bytes),
            bytes,
            meta,
        }
    };
    metas(fs).into_iter().map(of).collect()
}

/// Whether the file at `path` is a table, by the magic of its last page.
pub fn holds_frames(fs: &SimFs, path: &Path) -> bool {
    let b = fs.read_all(path).unwrap();
    b[b.len() - PAGE..].starts_with(b"GLUONTB3")
}

/// Replaces the file at `path`, durably.
pub fn rewrite(fs: &SimFs, path: &Path, bytes: &[u8]) {
    fs.remove(path).unwrap();
    let mut f = fs.create(path).unwrap();
    f.append(bytes).unwrap();
    f.sync().unwrap();
    drop(f);
    fs.sync_dir(dir()).unwrap();
}

/// Flips a bit of the bytes at `at` of table `t` in a copy of `fs`.
pub fn flipped(fs: &SimFs, t: &Table, at: &[usize]) -> SimFs {
    let fs = fs.fork();
    let mut b = t.bytes.clone();
    for &at in at {
        b[at] ^= 0x10;
    }
    rewrite(&fs, &t.path, &b);
    fs
}

/// Values of this store: in blocks of several rows and of one, behind their first
/// page but not cut, and cut into pieces.
pub fn len_of(i: u64) -> usize {
    match i % 40 {
        7 => 70_000 + (i as usize % 5) * 1_111,
        17 => 6_000,
        27 => 20_000,
        31 => 0,
        r => 60 + 17 * r as usize,
    }
}

/// Without a block cache: the budget has room for a dictionary then.
pub fn opts(packed: bool) -> Options {
    let mut o = options(0);
    if !packed {
        o.compression = CompressionOptions::off();
    }
    o
}

/// A value of row `i`: for 60 rows bytes that do not pack, for the next 60 phrases
/// of 100 such bytes. There are 64 phrases, so a block has few of them twice, and a
/// dictionary has all.
pub fn phrases(i: u64) -> Vec<u8> {
    let len = len_of(i);
    if (i / 60).is_multiple_of(2) {
        return value(2 * i, len);
    }
    let words =
        (0..len as u64 / 100 + 1).flat_map(|w| value(1_000_000 + 2 * (mix(i * 700 + w) % 64), 100));
    words.take(len).collect()
}

/// A closed store with one table of the keys `0..n`, all put once, and its model.
/// `packed`: with compression, and with a dictionary if there are 800 keys.
pub fn one_table(n: u64, packed: bool) -> (SimFs, Model, Table) {
    one_table_from(0, n, packed)
}

/// [`one_table`] with the same values, and keys from `from` on.
pub fn one_table_from(from: u64, n: u64, packed: bool) -> (SimFs, Model, Table) {
    let s = Store::with(opts(packed));
    let mut m = Model::new();
    for i in 0..n {
        let v = phrases(i);
        s.db.put(&key(from + i), &v).unwrap();
        m.insert(key(from + i), v);
    }
    s.db.flush().unwrap();
    s.db.close().unwrap();
    let fs = s.fs.inner.clone();
    let mut t = tables(&fs);
    assert_eq!(t.len(), 1);
    (fs, m, t.remove(0))
}

/// A closed store with three tables, the last with range tombstones and
/// deletes, and synced writes in the log.
pub fn mixed() -> (SimFs, Model) {
    let mut m = Model::new();
    let s = Store::with(options(1 << 20));
    let put = |s: &Store, m: &mut Model, i: u64, seed: u64| {
        let v = value(i + seed, len_of(i + seed));
        s.db.put(&key(i), &v).unwrap();
        m.insert(key(i), v);
    };
    for i in 0..500 {
        put(&s, &mut m, i, 0);
    }
    s.db.flush().unwrap();
    let s = s.reopen(opts(true));
    for i in (0..900).filter(|i| i % 3 != 0) {
        put(&s, &mut m, i, 1_000);
    }
    s.db.flush().unwrap();
    s.db.delete_range(&key(100), Some(&key(140))).unwrap();
    m.retain(|k, _| !(key(100)..key(140)).contains(k));
    for i in (0..900).filter(|i| i % 7 == 0) {
        s.db.delete(&key(i)).unwrap();
        m.remove(&key(i));
    }
    for i in 850..1_000 {
        put(&s, &mut m, i, 2_000);
    }
    s.db.flush().unwrap();
    for i in 990..1_010 {
        put(&s, &mut m, i, 3_000);
    }
    s.db.sync_wal().unwrap();
    s.db.close().unwrap();
    (s.fs.inner.clone(), m)
}

pub fn open(fs: &SimFs, o: Options) -> Db {
    Db::open(arc(fs), dir(), o).unwrap()
}

/// Whether `k` lies in one of `ranges`, both ends included.
pub fn within(ranges: &[KeyRange], k: &[u8]) -> bool {
    ranges.iter().any(|r| {
        r.lower.as_deref().is_none_or(|l| l <= k) && r.upper.as_deref().is_none_or(|u| k <= u)
    })
}

/// The pages of the parts of a table, by name; those it does not have are empty.
pub fn parts(t: &Table) -> Vec<(&'static str, Range<usize>)> {
    let f = &t.footer;
    let page = |a: u32, n: u32| a as usize * PAGE..(a + n) as usize * PAGE;
    let rd = f.rd.as_ref().map_or(0, |r| r.pages);
    let filter = u32::from(f.filter_planes) * f.filter_pages_per_plane;
    let note = f.index_first - t.footer.note_pages;
    vec![
        ("frames", page(0, f.frame_pages)),
        ("dictionary", page(f.frame_pages, f.codec.dict_pages)),
        ("filter", page(f.filter_first, filter)),
        ("range tombstone", page(note - rd, rd)),
        ("note", page(note, t.footer.note_pages)),
        ("index", page(f.index_first, f.index_pages)),
        ("footer", t.bytes.len() - PAGE..t.bytes.len()),
    ]
}

pub fn part(t: &Table, name: &str) -> Range<usize> {
    let p = parts(t).into_iter().find(|p| p.0 == name).unwrap().1;
    assert!(!p.is_empty(), "fixture: no {name}");
    p
}

/// The places in the file of the pieces of a cut end value, from the note: of each
/// the first stored byte; then the first byte of the list and the end of the list.
pub fn cut_value(t: &Table, f: &FrameInfo) -> (Vec<usize>, usize, usize) {
    let no = t.frames.iter().position(|x| x.first == f.first).unwrap();
    let notes = store::format::note_of(t.bytes.as_chunks().0);
    let v = &notes.iter().find(|n| n.0 == no).expect("an end value").1;
    assert!(v.raw > 16_384, "not a cut value");
    let page_end = (f.page as usize + 1) * PAGE;
    let mut pos = f.page as usize * PAGE + v.at;
    let mut at = Vec::new();
    for len in &v.lens {
        pos += if pos + len > page_end { 8 } else { 0 };
        at.push(pos);
        pos += len;
    }
    // The list ends where the next frame starts, a unit behind its bytes at least.
    let list = 2 * v.lens.len() + 8;
    let least = (pos + list).next_multiple_of(16);
    let end = match t.frames.get(no + 1) {
        Some(n) if n.page as usize * PAGE < least => least,
        _ => least.next_multiple_of(PAGE),
    };
    (at, end - list, end)
}

/// Frames with a cut value that are neither the first nor the last.
pub fn with_cut(t: &Table) -> Vec<&FrameInfo> {
    let inner = &t.frames[1..t.frames.len() - 1];
    let mut out = Vec::new();
    for f in inner {
        if let Some(r) = f.end_row()
            && len_of(r) > 16_384
        {
            out.push(f);
        }
    }
    assert!(out.len() > 2, "fixture: cut values");
    out
}
