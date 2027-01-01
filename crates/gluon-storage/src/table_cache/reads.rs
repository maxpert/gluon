//! What the load and the reads of a table take from its store.

use gluon_simd::Kernels;

use crate::compress::TableDict;
use crate::error::{Error, Result};
use crate::fs::ReadableFile;
use crate::table::{Dicts, Footer, Reader, Readers, Table, Tail};
use crate::table_base::pages::{ObjectIdentity, in_table, read_last};
use crate::table_base::sink::BuildCharge;

use super::{CodecScratch, LoadedTable, MetaCharge, TABLE_OVERHEAD};

/// Reads the last two pages of `file`, in one read, and checks them.
pub(super) fn read_tail(
    file: &dyn ReadableFile,
    pages: u32,
    id: &ObjectIdentity,
    k: &'static Kernels,
) -> Result<Tail> {
    let last = read_last(file, pages)?;
    Tail::of(&last, pages, id, k).map_err(|e| in_table(e, file, id.object_id))
}

/// The charge the table with footer `f` takes Full, estimated before anything
/// else is read.
pub(super) fn full_estimate(f: &Footer) -> u64 {
    let keys = f.smallest.capacity() + f.largest.capacity();
    Tail::full_bytes(f) + (size_of::<Table>() + keys + TABLE_OVERHEAD) as u64
}

impl BuildCharge for MetaCharge {
    fn set(&mut self, bytes: u64) {
        MetaCharge::set(self, bytes);
    }
}

/// The dictionaries of a table in a store: loaded on first use and
/// charged, as every table's ([`LoadedTable::slot_dict`]).
pub(crate) struct StoreDicts<'t>(pub(super) &'t LoadedTable, pub(super) &'t Table);

impl Dicts for StoreDicts<'_> {
    fn dict(&self, slot: usize) -> Result<&TableDict> {
        if slot == 0 {
            return Ok(self.1.no_dict());
        }
        let slot = u16::try_from(slot).map_err(|_| Error::corruption("a dictionary slot"))?;
        let entry = self
            .0
            .dict_entry()
            .ok_or_else(|| Error::corruption("a table outside a store"))?;
        self.0.slot_dict(entry, slot)
    }

    fn unpacked(&self) {
        self.0.count_decode();
    }
}

/// The store's buffers for one read of a table, taken on first use
/// and given back after it.
pub(super) struct Borrowed<'t> {
    table: &'t LoadedTable,
    scratch: Option<CodecScratch>,
}

impl<'t> Borrowed<'t> {
    pub(super) fn new(table: &'t LoadedTable) -> Borrowed<'t> {
        Borrowed {
            table,
            scratch: None,
        }
    }
}

impl Readers for Borrowed<'_> {
    fn reader(&mut self) -> &mut Reader {
        let table = self.table;
        let fresh = self.scratch.is_none();
        let sc = self.scratch.get_or_insert_with(|| table.take_scratch());
        let r = sc.reader.get_or_insert_with(|| {
            Box::new(match table.cache() {
                // A plain charge, as the codec scratch's.
                Some(c) => Reader::charged(Box::new(MetaCharge::new(&c.ledger, None))),
                None => Reader::default(),
            })
        });
        if fresh {
            r.clear();
        }
        r
    }
}

impl Drop for Borrowed<'_> {
    fn drop(&mut self) {
        if let Some(mut sc) = self.scratch.take() {
            if let Some(r) = &mut sc.reader {
                r.settle();
            }
            self.table.give_scratch(sc);
        }
    }
}
