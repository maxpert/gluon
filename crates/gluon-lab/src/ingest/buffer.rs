//! The active buffer (design 03 §2.2): an append-only arena with an index.
//!
//! # Layout (in memory only; nothing here is persisted)
//!
//! - **Arena.** Records in arrival order, each
//!   `{ seq u64, hash u64, key_len u16, value_len u16, kind u8, key, value }`
//!   ([`HEADER`] = 21 bytes, then the bytes). `hash` is the key's XXH3-64
//!   with `SEED_TABLE`, computed once at append; the index probes with it
//!   and the seal derives page tags from it without hashing again. Design
//!   03's `prev` link is left out: it serves snapshot reads, which P2 does
//!   not have.
//! - **Hash index.** Open addressing over groups of 16 slots. Each group
//!   has 16 one-byte tags (0 = empty; otherwise the hash's top 7 bits with
//!   the high bit set) probed with `match16_u8`, and 16 `u32` record
//!   offsets. It maps a key to its newest record. The table doubles when
//!   it would pass 7/8 full.
//!
//! # Capacity
//!
//! [`ActiveBuffer::used`] is the arena's length plus the index's size (5
//! bytes per slot), and never exceeds the capacity. A record is refused
//! with `Full` when the arena bytes it adds, plus the index the append
//! would need (doubled, if it must grow), do not fit.

use std::cmp::Ordering;

use gluon_storage::key::{Kind, key_hash};

use super::sort::seal_order;
use super::{FrozenRun, IngestError, Lookup, MAX_KEY_LEN, MAX_VALUE_LEN, SealSort};

/// Bytes of a record header in the arena.
pub(super) const HEADER: usize = 21;

/// Slots per index group: one `match16_u8` probe.
const GROUP: usize = 16;

/// Index bytes per slot: one tag and one `u32` offset.
const SLOT_BYTES: usize = 5;

/// A fixed-capacity, append-only record arena with an index for point reads.
///
/// Records are appended in arrival order. The caller supplies sequence
/// numbers, which must be non-zero and strictly rising.
#[derive(Debug)]
pub struct ActiveBuffer {
    capacity: usize,
    arena: Vec<u8>,
    records: usize,
    /// Distinct keys in the index.
    keys: usize,
    /// Index groups in use; a power of two. `tags` and `slots` hold
    /// `groups * GROUP` entries.
    groups: usize,
    tags: Vec<u8>,
    slots: Vec<u32>,
    /// Common prefix length of every key held; meaningless when empty.
    cp: usize,
}

/// One record, borrowed from the arena.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rec<'a> {
    pub(super) seq: u64,
    pub(super) hash: u64,
    pub(super) kind: Kind,
    pub(super) key: &'a [u8],
    pub(super) value: &'a [u8],
}

impl Rec<'_> {
    /// `(key ascending, seq descending)`.
    pub(super) fn cmp_internal(&self, other: &Rec<'_>) -> Ordering {
        self.key
            .cmp(other.key)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

fn index_tag(hash: u64) -> u8 {
    (hash >> 57) as u8 | 0x80
}

fn le_u64(b: &[u8]) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[..8]);
    u64::from_le_bytes(a)
}

impl ActiveBuffer {
    /// An empty buffer of `capacity` arena bytes.
    ///
    /// # Panics
    ///
    /// If `capacity` is above `u32::MAX`: records are addressed by `u32`
    /// offsets.
    pub fn with_capacity(capacity: usize) -> ActiveBuffer {
        assert!(
            u32::try_from(capacity).is_ok(),
            "active buffer capacity {capacity} above u32::MAX"
        );
        ActiveBuffer {
            capacity,
            arena: Vec::with_capacity(capacity),
            records: 0,
            keys: 0,
            groups: 1,
            tags: vec![0; GROUP],
            slots: vec![0; GROUP],
            cp: 0,
        }
    }

    /// The capacity given at construction.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Arena bytes in use: at least the key and value bytes of every
    /// record held, and never more than [`ActiveBuffer::capacity`].
    pub fn used(&self) -> usize {
        self.arena.len() + self.index_bytes()
    }

    /// Records held (every put and delete, versions included).
    pub fn len(&self) -> usize {
        self.records
    }

    /// Whether no record is held.
    pub fn is_empty(&self) -> bool {
        self.records == 0
    }

    /// Appends a put. `Err(Full)` when the record does not fit; a refused
    /// record leaves the buffer unchanged.
    pub fn put(&mut self, seq: u64, key: &[u8], value: &[u8]) -> Result<(), IngestError> {
        self.append(seq, Kind::Value, key, value)
    }

    /// Appends a delete. `Err(Full)` when the record does not fit; a
    /// refused record leaves the buffer unchanged.
    pub fn delete(&mut self, seq: u64, key: &[u8]) -> Result<(), IngestError> {
        self.append(seq, Kind::Tombstone, key, &[])
    }

    /// The newest version of `key` in this buffer.
    pub fn get(&self, key: &[u8]) -> Option<Lookup<'_>> {
        let slot = self.find(key, key_hash(key)).ok()?;
        let r = self.record(self.slots[slot] as usize);
        Some(match r.kind {
            Kind::Value => Lookup::Value(r.value),
            Kind::Tombstone => Lookup::Deleted,
        })
    }

    /// Sorts the records by `(key ascending, seq descending)` with `sort`
    /// and builds a frozen run of `GB2` data pages stamped with
    /// `object_id`. The buffer is left as it was, so a benchmark can seal
    /// the same contents repeatedly.
    pub fn seal(&self, object_id: u64, sort: SealSort) -> FrozenRun {
        let order = seal_order(self, sort);
        FrozenRun::build(object_id, order.len(), |i| self.record(order[i] as usize))
    }

    /// The record order a seal with `sort` uses, without building pages.
    /// For the P2 benchmark's breakdown of seal time.
    #[doc(hidden)]
    pub fn sort_order(&self, sort: SealSort) -> Vec<u32> {
        seal_order(self, sort)
    }

    /// The packed prefix column the prefix sorts sort, in arrival order.
    /// For the P2 benchmark's column-sort comparison.
    #[doc(hidden)]
    pub fn prefix_column(&self) -> Vec<u64> {
        super::sort::prefix_column(self, &self.offsets()).0
    }

    // -----------------------------------------------------------------------
    // Crate-internal

    /// Empties the buffer and keeps its allocations, so the next buffer
    /// does not fault in fresh memory.
    pub(super) fn clear(&mut self) {
        self.arena.clear();
        self.records = 0;
        self.keys = 0;
        self.groups = 1;
        self.tags.truncate(GROUP);
        self.tags.fill(0);
        self.slots.truncate(GROUP);
        self.cp = 0;
    }

    /// Common prefix length of every key held (0 when empty).
    pub(super) fn common_prefix(&self) -> usize {
        if self.records == 0 { 0 } else { self.cp }
    }

    /// The record at arena offset `off`. Offsets come from the index or
    /// from [`ActiveBuffer::offsets`], so they always name a record.
    pub(super) fn record(&self, off: usize) -> Rec<'_> {
        let h = &self.arena[off..off + HEADER];
        let klen = usize::from(u16::from_le_bytes([h[16], h[17]]));
        let vlen = usize::from(u16::from_le_bytes([h[18], h[19]]));
        let kind = if h[20] == 0 {
            Kind::Value
        } else {
            Kind::Tombstone
        };
        let k = off + HEADER;
        Rec {
            seq: le_u64(&h[0..8]),
            hash: le_u64(&h[8..16]),
            kind,
            key: &self.arena[k..k + klen],
            value: &self.arena[k + klen..k + klen + vlen],
        }
    }

    /// Every record's offset, in arrival order.
    pub(super) fn offsets(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.records);
        let mut off = 0usize;
        while off < self.arena.len() {
            out.push(off as u32);
            let h = &self.arena[off..off + HEADER];
            let klen = usize::from(u16::from_le_bytes([h[16], h[17]]));
            let vlen = usize::from(u16::from_le_bytes([h[18], h[19]]));
            off += HEADER + klen + vlen;
        }
        out
    }

    // -----------------------------------------------------------------------
    // Private

    fn index_bytes(&self) -> usize {
        self.groups * GROUP * SLOT_BYTES
    }

    /// Whether `keys` distinct keys fit `groups` groups at 7/8 load.
    fn fits(keys: usize, groups: usize) -> bool {
        keys * 8 <= groups * GROUP * 7
    }

    fn append(
        &mut self,
        seq: u64,
        kind: Kind,
        key: &[u8],
        value: &[u8],
    ) -> Result<(), IngestError> {
        if key.len() > MAX_KEY_LEN {
            return Err(IngestError::KeyTooLong(key.len()));
        }
        if value.len() > MAX_VALUE_LEN {
            return Err(IngestError::ValueTooLong(value.len()));
        }
        let hash = key_hash(key);
        let found = self.find(key, hash);
        let grow = found.is_err() && !Self::fits(self.keys + 1, self.groups);
        let index = if grow {
            2 * self.index_bytes()
        } else {
            self.index_bytes()
        };
        let rec = HEADER + key.len() + value.len();
        if self.arena.len() + rec + index > self.capacity {
            return Err(IngestError::Full);
        }

        let off = self.arena.len() as u32;
        let a = &mut self.arena;
        a.extend_from_slice(&seq.to_le_bytes());
        a.extend_from_slice(&hash.to_le_bytes());
        a.extend_from_slice(&(key.len() as u16).to_le_bytes());
        a.extend_from_slice(&(value.len() as u16).to_le_bytes());
        a.push(kind as u8);
        a.extend_from_slice(key);
        a.extend_from_slice(value);

        match found {
            Ok(slot) => self.slots[slot] = off,
            Err(slot) => {
                if grow {
                    self.grow();
                    let slot = self
                        .find(key, hash)
                        .expect_err("a new key is absent after growth");
                    self.occupy(slot, hash, off);
                } else {
                    self.occupy(slot, hash, off);
                }
                self.keys += 1;
            }
        }
        self.cp = if self.records == 0 {
            key.len()
        } else {
            let first = self.record(0).key;
            gluon_simd::kernels().mismatch(&first[..self.cp], key)
        };
        self.records += 1;
        Ok(())
    }

    fn occupy(&mut self, slot: usize, hash: u64, off: u32) {
        self.tags[slot] = index_tag(hash);
        self.slots[slot] = off;
    }

    /// `Ok(slot)` holding `key`'s newest record, or `Err(slot)`: the empty
    /// slot where `key` would go.
    fn find(&self, key: &[u8], hash: u64) -> Result<usize, usize> {
        let k = gluon_simd::kernels();
        let mask = self.groups - 1;
        let tag = index_tag(hash);
        let mut g = hash as usize & mask;
        loop {
            let base = g * GROUP;
            let tags: &[u8; GROUP] = self.tags[base..base + GROUP]
                .try_into()
                .expect("a group is 16 tags");
            let mut m = k.match16_u8(tags, tag);
            while m != 0 {
                let slot = base + m.trailing_zeros() as usize;
                if self.record(self.slots[slot] as usize).key == key {
                    return Ok(slot);
                }
                m &= m - 1;
            }
            let empty = k.match16_u8(tags, 0);
            if empty != 0 {
                return Err(base + empty.trailing_zeros() as usize);
            }
            // The table is at most 7/8 full, so some group has room.
            g = (g + 1) & mask;
        }
    }

    /// Doubles the index and reinserts every key.
    fn grow(&mut self) {
        let old_tags = std::mem::take(&mut self.tags);
        let old_slots = std::mem::take(&mut self.slots);
        self.groups *= 2;
        self.tags = vec![0; self.groups * GROUP];
        self.slots = vec![0; self.groups * GROUP];
        for (&t, &off) in old_tags.iter().zip(&old_slots) {
            if t != 0 {
                let r = self.record(off as usize);
                let slot = self
                    .find(r.key, r.hash)
                    .expect_err("keys are distinct in the index");
                let hash = r.hash;
                self.occupy(slot, hash, off);
            }
        }
    }
}
