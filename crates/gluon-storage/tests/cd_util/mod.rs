//! A scan of a whole store that checks how a value that does not decode shows.

#![allow(dead_code)]

use gluon_storage::Db;

use crate::cc_util::show;

/// The current `(key, value)` of a valid iterator, under the lazy-decode rule (modelled on
/// RocksDB's iterator status): `value()` decodes on its first call; if that fails it returns
/// `None`, the iterator records a sticky `Corruption`, and the next step (`next` when `!rev`, else
/// `prev`) returns it. So a `None` here takes that step and returns its `Err`; a step that then
/// succeeds breaks the rule and panics.
pub fn pair(
    it: &mut gluon_storage::DbIter<'_>,
    rev: bool,
) -> gluon_storage::Result<(Vec<u8>, Vec<u8>)> {
    let k = it.key().expect("valid: a key").to_vec();
    if let Some(v) = it.value() {
        return Ok((k, v.to_vec()));
    }
    let step = if rev { it.prev() } else { it.next() };
    match step {
        Err(e) => Err(e),
        Ok(()) => panic!(
            "value() None while valid on {}, then {} returned Ok (want the sticky Corruption)",
            show(&k),
            if rev { "prev()" } else { "next()" }
        ),
    }
}

/// Every `(key, value)` the store holds, by a full forward scan.
pub fn scan_all(db: &Db) -> gluon_storage::Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut it = db.iter(gluon_storage::IterOptions::default())?;
    it.seek_to_first()?;
    let mut out = Vec::new();
    while it.valid() {
        out.push(pair(&mut it, false)?);
        it.next()?;
    }
    Ok(out)
}
