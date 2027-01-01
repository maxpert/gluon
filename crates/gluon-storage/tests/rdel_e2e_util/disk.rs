//! What the store wrote, read without the engine's read paths: the
//! manifest's tables (`manifest::recover`) and each table file opened by
//! `Table::open` with its identity, its fragments as plain data.

use std::path::PathBuf;

use gluon_storage::fs::SimFs;
use gluon_storage::key::Seq;
use gluon_storage::manifest::{TableMeta, VersionState, recover};
use gluon_storage::page::ObjectIdentity;
use gluon_storage::range_del::FragList;
use gluon_storage::table::Table;

use super::model::show;
use super::{dir, dynfs};

/// One fragment as plain data: `[start, end)` with its list, newest first.
#[derive(Clone, PartialEq, Eq)]
pub struct Frag {
    pub start: Vec<u8>,
    pub end: Option<Vec<u8>>,
    pub seqs: Vec<Seq>,
}

impl std::fmt::Debug for Frag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{}, {}) {:?}",
            show(&self.start),
            self.end.as_deref().map_or_else(|| "inf".to_owned(), show),
            self.seqs
        )
    }
}

pub fn frags_of(l: &FragList) -> Vec<Frag> {
    (0..l.len())
        .map(|i| Frag {
            start: l.start(i).to_vec(),
            end: l.end(i).map(<[u8]>::to_vec),
            seqs: l.seqs(i).to_vec(),
        })
        .collect()
}

fn varint_len(mut v: u64) -> u64 {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

/// A fragment's record bytes in the section stream (FORMAT.md section
/// 5.9).
pub fn record_bytes(f: &Frag) -> u64 {
    let el = f.end.as_ref().map_or(0, Vec::len) as u64;
    varint_len(f.start.len() as u64)
        + varint_len(el)
        + varint_len(f.seqs.len() as u64)
        + f.start.len() as u64
        + el
        + 8 * f.seqs.len() as u64
}

/// A list's stream bytes.
pub fn stream_bytes(frags: &[Frag]) -> u64 {
    frags.iter().map(record_bytes).sum()
}

/// The store's manifest, recovered.
pub fn manifest(fs: &SimFs) -> VersionState {
    recover(&dynfs(fs), dir()).unwrap_or_else(|e| panic!("manifest::recover: {e}"))
}

/// Every table of the manifest: (level, record).
pub fn tables(fs: &SimFs) -> Vec<(usize, TableMeta)> {
    manifest(fs)
        .levels
        .into_iter()
        .enumerate()
        .flat_map(|(l, ts)| ts.into_iter().map(move |t| (l, t)))
        .collect()
}

pub fn table_path(number: u64) -> PathBuf {
    dir().join(format!("{number:016x}.gtb"))
}

/// Opens table `m`'s file with its identity.
pub fn open_table(fs: &SimFs, m: &TableMeta) -> Table {
    let id = ObjectIdentity {
        store_uuid: m.store_uuid,
        origin_shard: m.origin_shard,
        object_id: m.number,
        nonce: m.nonce,
    };
    let pages = u32::try_from(m.size / 4096).unwrap();
    let file = dynfs(fs).open(&table_path(m.number));
    let file = file.unwrap_or_else(|e| panic!("open the file of table {}: {e}", m.number));
    Table::open(file, pages, &id)
        .unwrap_or_else(|e| panic!("Table::open of table {}: {e}", m.number))
}

/// Table `m`'s fragments as plain data (empty with no section).
pub fn table_frags(fs: &SimFs, m: &TableMeta) -> Vec<Frag> {
    open_table(fs, m)
        .range_dels()
        .map_or_else(Vec::new, |l| frags_of(l))
}

/// The bounds of `[s, e)` and `[s2, e2)` meet.
pub fn meets(s: &[u8], e: Option<&[u8]>, s2: &[u8], e2: Option<&[u8]>) -> bool {
    e.is_none_or(|e| s2 < e) && e2.is_none_or(|e2| s < e2)
}

/// The WAL directory.
pub fn wal_dir() -> PathBuf {
    gluon_storage::wal::segment_path(dir(), 1)
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Every WAL file's bytes, by name.
pub fn wal_files(fs: &SimFs) -> std::collections::BTreeMap<String, Vec<u8>> {
    use gluon_storage::fs::Fs;
    let d = wal_dir();
    fs.list(&d)
        .unwrap_or_default()
        .into_iter()
        .map(|n| {
            let b = fs.read_all(&d.join(&n)).unwrap();
            (n, b)
        })
        .collect()
}

/// The WAL segments present, by number.
pub fn wal_segments(fs: &SimFs) -> Vec<u64> {
    wal_files(fs)
        .keys()
        .filter_map(|n| n.strip_suffix(".log"))
        .filter_map(|h| u64::from_str_radix(h, 16).ok())
        .collect()
}
