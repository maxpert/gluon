//! The group builder (design 04 §1.4, §1.5).

use gluon_storage::Result;

use super::{Cutoffs, GroupTable, Kind, Seq};

/// Packs entries, added in internal order (user key ascending, then seq
/// descending), into groups and a large region.
///
/// Every byte is fixed by the entry stream, `(C, O)`, `object_id` and
/// `nonce` (§1.4). The key page closes before an entry when the page with
/// it (`rend` column and `rhash` included) would pass 4,072 bytes, when `n`
/// would pass 256, when design 03's tie rule fires, or when the run would
/// pass 64 pages.
#[derive(Debug)]
pub struct GroupBuilder {
    cutoffs: Cutoffs,
    object_id: u64,
    nonce: u64,
}

impl GroupBuilder {
    pub fn new(cutoffs: Cutoffs, object_id: u64, nonce: u64) -> GroupBuilder {
        GroupBuilder {
            cutoffs,
            object_id,
            nonce,
        }
    }

    /// Appends one entry. `InvalidArgument` for a key over 1,024 bytes, a
    /// value over 67,108,864 bytes, a tombstone with a value, a seq above
    /// `MAX_SEQ`, or an entry out of internal order.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        let _ = (
            key,
            seq,
            kind,
            value,
            self.cutoffs,
            self.object_id,
            self.nonce,
        );
        todo!("slice 027: GroupBuilder::add")
    }

    /// Closes the last group, appends the large region and returns the
    /// table. `InvalidArgument` when no entry was added.
    pub fn finish(self) -> Result<GroupTable> {
        todo!("slice 027: GroupBuilder::finish")
    }
}
