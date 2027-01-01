//! Writes one frame table: the frames, the dictionaries, the filter, the range
//! tombstones, the note, the index and the footer.

use std::sync::Arc;

use gluon_simd::Kernels;

use crate::compress::{Codec, EncodePool, TableEncDict};
use crate::error::{Error, Result};
use crate::frame::writer::{FrameWriter, Given, ValueSource};
use crate::key::{Kind, Seq, key_hash};
use crate::page::{CODEC_MASK_SIMDLZ, ObjectIdentity, PAGE_SIZE, PageBuf};
use crate::range_del::FragList;
use crate::table_base::filter::{
    DEFAULT_FILTER_MILLIBITS_PER_KEY, FILTER_SLOTS_PER_PLANE, filter_pages,
};
use crate::table_base::footer::{DictEntry, Footer, FooterCodec, FooterForm};
use crate::table_base::index::write_index;
use crate::table_base::pages::{PAGE_TYPE_FILTER, common_prefix, seal};
use crate::table_base::range_dels::write_section;
use crate::table_base::sink::{BuildCharge, Hashes, KeyHashes, PageSink, set_charge};

use super::note;

/// How a frame table is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableOptions {
    /// Filter bits per key, in thousandths.
    pub filter_millibits_per_key: u32,
    /// How blocks are packed.
    pub codec: Codec,
}

impl Default for TableOptions {
    fn default() -> Self {
        // The `Density10Bits` canary: a lower density than the default.
        let filter_millibits_per_key =
            if crate::entry_cache::planted(crate::entry_cache::Canary::Density10Bits) {
                10_000
            } else {
                DEFAULT_FILTER_MILLIBITS_PER_KEY
            };
        TableOptions {
            filter_millibits_per_key,
            codec: Codec::Simdlz,
        }
    }
}

/// What a finished table is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltTable {
    /// Pages of the file; the footer is the last.
    pub pages: u32,
    /// Its footer.
    pub footer: Footer,
}

#[derive(Debug, Default)]
struct Counts {
    entries: u64,
    distinct: u64,
    tombstones: u64,
    min_seq: Seq,
    max_seq: Seq,
    key_bytes: u64,
    value_bytes: u64,
}

/// A charge and what it was last set to; 0 once the builder is gone.
#[derive(Debug, Default)]
struct Charged {
    to: Option<Box<dyn BuildCharge>>,
    bytes: u64,
}

impl Charged {
    fn set(&mut self, bytes: u64) {
        set_charge(&mut self.to, &mut self.bytes, bytes);
    }
}

impl Drop for Charged {
    fn drop(&mut self) {
        self.set(0);
    }
}

/// The charges of what a builder holds.
#[derive(Debug, Default)]
struct Charges {
    /// What only the build needs, and `kept` too if that has no charge of its own.
    working: Charged,
    /// The index entries, the note and the filter: what the open table holds later.
    kept: Charged,
}

impl Charges {
    fn any(&self) -> bool {
        self.working.to.is_some() || self.kept.to.is_some()
    }

    fn set(&mut self, working: u64, kept: u64) {
        if self.kept.to.is_some() {
            self.working.set(working);
            self.kept.set(kept);
        } else {
            self.working.set(working + kept);
        }
    }
}

/// The builder of a frame table. Rows come in internal order: keys rising,
/// the versions of a key newest first.
#[derive(Debug)]
pub struct TableBuilder<S: PageSink> {
    frames: FrameWriter<S>,
    options: TableOptions,
    id: ObjectIdentity,
    k: &'static Kernels,
    dict: Option<Arc<TableEncDict>>,
    hashes: Hashes,
    /// Whether `hashes` holds every key's; else they are given at the end.
    keep_hashes: bool,
    counts: Counts,
    smallest: Vec<u8>,
    range_dels: Option<Arc<FragList>>,
    /// [`TableBuilder::set_form`].
    form: (u64, Option<Seq>),
    charge: Charges,
    /// What of the charge the hashes are.
    charged_hashes: u64,
    failed: bool,
}

fn too_long() -> Error {
    Error::InvalidArgument("the table passes 2^32 pages".into())
}

impl<S: PageSink> TableBuilder<S> {
    /// A builder that packs on the caller's thread. `dict` is the dictionary
    /// for all its value blocks.
    pub fn new(
        sink: S,
        options: TableOptions,
        id: ObjectIdentity,
        dict: Option<Arc<TableEncDict>>,
    ) -> TableBuilder<S> {
        Self::with_pool(sink, options, id, dict, None, gluon_simd::kernels())
    }

    /// For tests. As [`TableBuilder::new`], with `threads` encoders of its own and
    /// `kernels`. The bytes are the same. 0 threads are an `InvalidArgument`,
    /// as they are in a store's options.
    #[doc(hidden)]
    pub fn with_threads(
        sink: S,
        options: TableOptions,
        id: ObjectIdentity,
        dict: Option<Arc<TableEncDict>>,
        threads: usize,
        kernels: &'static Kernels,
    ) -> Result<TableBuilder<S>> {
        if threads == 0 {
            return Err(Error::InvalidArgument("a builder with 0 encoders".into()));
        }
        let pool = Arc::new(EncodePool::start(threads)?);
        Ok(Self::with_pool(
            sink,
            options,
            id,
            dict,
            Some(pool),
            kernels,
        ))
    }

    /// As [`TableBuilder::new`], packing on the threads of `pool`.
    pub(crate) fn with_pool(
        sink: S,
        options: TableOptions,
        id: ObjectIdentity,
        dict: Option<Arc<TableEncDict>>,
        pool: Option<Arc<EncodePool>>,
        k: &'static Kernels,
    ) -> TableBuilder<S> {
        let pack = options.codec != Codec::None;
        let dict = dict.filter(|_| pack);
        TableBuilder {
            frames: FrameWriter::new(sink, id, k, pack, dict.clone(), pool),
            options,
            id,
            k,
            dict,
            hashes: Hashes::default(),
            keep_hashes: true,
            counts: Counts::default(),
            smallest: Vec::new(),
            range_dels: None,
            form: (0, None),
            charge: Charges::default(),
            charged_hashes: 0,
            failed: false,
        }
    }

    /// Reports the bytes the builder holds to `charge` from now on.
    pub fn charged(mut self, charge: Box<dyn BuildCharge>) -> Self {
        self.charge.working.to = Some(charge);
        self.recharge();
        self
    }

    /// As [`TableBuilder::charged`], but reports the index entries, the note and
    /// the filter to `kept`: they grow with the table.
    pub(crate) fn charged_apart(
        mut self,
        working: Box<dyn BuildCharge>,
        kept: Box<dyn BuildCharge>,
    ) -> Self {
        self.charge.kept.to = Some(kept);
        self.charged(working)
    }

    /// Keeps no key hash: [`TableBuilder::finish_with_key_hashes`] ends the
    /// table. Before the first row.
    pub(crate) fn without_hashes(mut self) -> Self {
        self.keep_hashes = false;
        self
    }

    /// At most `n` encoders of its pool work for it at once. Changes no byte. Before
    /// the first row.
    pub(crate) fn limit_encoders(mut self, n: usize) -> Self {
        self.frames.limit_encoders(n);
        self
    }

    /// The table is written with the options `id` stands for
    /// ([`FooterForm::id`]). `bottom`: with nothing below it, every version at
    /// or below this sequence cleaned.
    pub(crate) fn set_form(&mut self, id: u64, bottom: Option<Seq>) {
        self.form = (id, bottom);
    }

    /// [`FrameWriter::mark`].
    pub(crate) fn mark(&mut self) -> u64 {
        self.frames.mark()
    }

    /// [`FrameWriter::marked`].
    pub(crate) fn marked(&mut self) -> Result<u64> {
        if self.failed {
            return Err(Error::Poisoned);
        }
        self.failed = true;
        let got = self.frames.marked()?;
        self.failed = false;
        self.recharge();
        Ok(got)
    }

    /// The table's range tombstones, in canonical form; any others end the build, so
    /// that no table is written without them.
    pub fn range_dels(&mut self, list: Arc<FragList>) -> Result<()> {
        if !list.is_canonical() {
            self.failed = true;
            return Err(Error::InvalidArgument(
                "range tombstones that are not canonical".into(),
            ));
        }
        self.range_dels = Some(list).filter(|l| !l.is_empty());
        Ok(())
    }

    /// Adds a row. A row that may not come next is an `InvalidArgument` and
    /// changes nothing; any other error ends the build. The value is copied;
    /// [`TableBuilder::add_source`] leaves it where it is.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        self.add_given(key, seq, seq, kind, Given::Bytes(value))
    }

    /// Adds a row whose value is read piece by piece.
    pub fn add_source(&mut self, key: &[u8], seq: Seq, value: Box<dyn ValueSource>) -> Result<()> {
        let read = &mut |at: usize, out: &mut [u8]| value.read_at(at, out);
        self.add_given(key, seq, seq, Kind::Value, Given::Read(value.len(), read))
    }

    /// Adds a row stored at `seq` that was written at `original`.
    pub(crate) fn add_given(
        &mut self,
        key: &[u8],
        seq: Seq,
        original: Seq,
        kind: Kind,
        value: Given<'_>,
    ) -> Result<()> {
        if self.failed {
            return Err(Error::Poisoned);
        }
        let (hash, len) = (key_hash(key), value.len());
        let same_key = self.frames.check(key, seq, kind, len)?;
        // Any error from here on leaves a row half added.
        self.failed = true;
        self.frames.add(key, hash, seq, kind, value, same_key)?;
        self.failed = false;
        let c = &mut self.counts;
        let original = original.max(seq);
        if c.entries == 0 {
            self.smallest = key.to_vec();
            (c.min_seq, c.max_seq) = (seq, original);
        }
        c.entries += 1;
        c.min_seq = c.min_seq.min(seq);
        c.max_seq = c.max_seq.max(original);
        c.tombstones += u64::from(kind == Kind::Tombstone);
        c.key_bytes += key.len() as u64;
        c.value_bytes += len as u64;
        if !same_key {
            c.distinct += 1;
            if self.keep_hashes {
                self.hashes.push(hash);
            }
        }
        // Most rows change nothing: the charge is exact after every row.
        let hashes = self.hashes_held();
        let most = self.frames.changed();
        if self.charge.any() && (most.is_some() || hashes != self.charged_hashes) {
            self.charged_hashes = hashes;
            if let Some(most) = most {
                let kept = self.frames.kept_bytes() as u64;
                self.charge.set(most as u64 + hashes, kept);
            }
            self.recharge();
        }
        Ok(())
    }

    /// Bytes the builder holds now.
    pub fn buffered_bytes(&self) -> u64 {
        self.working_bytes() + self.frames.kept_bytes() as u64
    }

    fn working_bytes(&self) -> u64 {
        self.frames.working_bytes() as u64 + self.hashes_held()
    }

    fn hashes_held(&self) -> u64 {
        if self.keep_hashes {
            self.hashes.memory_bytes()
        } else {
            0
        }
    }

    fn recharge(&mut self) {
        let (working, kept) = (self.working_bytes(), self.frames.kept_bytes() as u64);
        self.charge.set(working, kept);
    }

    /// Writes the rest of the table and gives back the sink, which has synced
    /// the file.
    pub fn finish(self) -> Result<(S, BuiltTable)> {
        self.finish_with(None)
    }

    /// As [`TableBuilder::finish`], with the `key_hash` of each distinct key
    /// from `hashes`: for a builder made with
    /// [`TableBuilder::without_hashes`].
    pub(crate) fn finish_with_key_hashes(
        self,
        hashes: &mut KeyHashes<'_>,
    ) -> Result<(S, BuiltTable)> {
        self.finish_with(Some(hashes))
    }

    fn finish_with(mut self, given: Option<&mut KeyHashes<'_>>) -> Result<(S, BuiltTable)> {
        if self.failed {
            return Err(Error::Poisoned);
        }
        let (id, k, seed) = (self.id, self.k, self.id.seed());
        let c = &self.counts;
        if c.entries == 0 && self.range_dels.is_none() {
            return Err(Error::InvalidArgument("a table without rows".into()));
        }
        let rows = c.entries > 0;
        let largest = self.frames.last_key().to_vec();
        let (mut sink, totals) = self.frames.finish()?;
        // What stays until the end; each part below is charged on top of it
        // before it exists.
        let ends = (self.smallest.capacity() + largest.capacity()) as u64;
        let kept = totals.memory_bytes() as u64;
        let charges = &mut self.charge;
        let mut charge = |more: u64, filter: u64| charges.set(ends + more, kept + filter);
        let hashes = std::mem::take(&mut self.hashes);
        let page_bytes = |pages: usize| (pages * PAGE_SIZE) as u64;
        let mut next = totals.pages;
        let mut put = |sink: &mut S, pages: &[PageBuf]| -> Result<u32> {
            let first = next;
            let n = u32::try_from(pages.len()).map_err(|_| too_long())?;
            next = next.checked_add(n).ok_or_else(too_long)?;
            sink.append_pages(pages)?;
            Ok(first)
        };

        // Every frame names the dictionary, so it is there if there are frames.
        let dict = self.dict.as_ref().filter(|_| rows);
        let packed = totals.packed || dict.is_some();
        let mut codec = FooterCodec {
            codec_mask: if packed { CODEC_MASK_SIMDLZ } else { 0 },
            packed_raw_bytes: totals.packed_raw,
            ..FooterCodec::default()
        };
        if let Some(d) = dict {
            let n = d.as_bytes().len().div_ceil(PAGE_SIZE);
            charge(hashes.held_bytes() + page_bytes(n), 0);
            let mut pages = vec![[0u8; PAGE_SIZE]; n];
            pages.as_flattened_mut()[..d.as_bytes().len()].copy_from_slice(d.as_bytes());
            codec.dict_first = put(&mut sink, &pages)?;
            codec.dict_pages = pages.len() as u32;
            codec.dicts.push(DictEntry {
                dict_id: d.id(),
                first: 0,
                len: d.as_bytes().len() as u32,
            });
        }

        let mb = self.options.filter_millibits_per_key;
        let (mut filter_first, mut filter_ppp, mut filter_blocks) = (0, 0, 0);
        if rows {
            let blocks = u128::from(c.distinct) * u128::from(mb);
            filter_blocks =
                u32::try_from(blocks.div_ceil(256_000).max(1)).map_err(|_| too_long())?;
            filter_ppp = filter_blocks.div_ceil(FILTER_SLOTS_PER_PLANE);
            charge(hashes.held_bytes(), page_bytes(filter_ppp as usize));
            let mut count = 0;
            let mut pages = match given {
                None => filter_pages(filter_blocks, &mut |each| {
                    count = c.distinct;
                    hashes.iter().for_each(each);
                }),
                Some(given) => filter_pages(filter_blocks, &mut |each| {
                    given(&mut |h| {
                        count += 1;
                        each(h);
                    });
                }),
            };
            if count != c.distinct {
                return Err(Error::InvalidArgument(format!(
                    "{count} key hashes given for {} distinct keys",
                    c.distinct
                )));
            }
            filter_first = totals.pages + codec.dict_pages;
            for (i, p) in pages.iter_mut().enumerate() {
                let no = filter_first.checked_add(i as u32).ok_or_else(too_long)?;
                seal(p, id.object_id, no, PAGE_TYPE_FILTER, seed, k);
            }
            put(&mut sink, &pages)?;
        }
        drop(hashes);
        let mut charge = |more: u64| charge(more, 0);
        charge(0);

        let rd = match &self.range_dels {
            Some(l) => {
                let rd = write_section(&mut sink, l, next, id, k, &mut charge)?;
                next = next.checked_add(rd.pages).ok_or_else(too_long)?;
                Some(rd)
            }
            None => None,
        };

        let mut note_pages = 0;
        // Some pages at a time: the note of many long values is long.
        for part in totals.note.chunks(64 * note::PAGE_BYTES) {
            charge(page_bytes(part.len().div_ceil(note::PAGE_BYTES)));
            let pages = note::pages(part, next, &id, k).ok_or_else(too_long)?;
            sink.append_pages(&pages)?;
            // `pages` fits: `note::pages` checked their numbers.
            note_pages += pages.len() as u32;
            next = next.checked_add(pages.len() as u32).ok_or_else(too_long)?;
        }

        let index_first = next;
        let (mut index_pages, mut index_levels) = (0, 0);
        if rows {
            (index_pages, index_levels) =
                write_index(&mut sink, &totals.refs, id, k, index_first, &mut charge)?;
        }
        let end = index_first.checked_add(index_pages).ok_or_else(too_long)?;
        let pages = end.checked_add(1).ok_or_else(too_long)?;
        let frames = totals.refs.rows() as u32;
        let form = match self.form {
            (id, bottom) if rows => FooterForm {
                id,
                settled: id != 0
                    && rd.is_none()
                    && c.tombstones == 0
                    && c.distinct == c.entries
                    && bottom.is_some_and(|oldest| c.max_seq <= oldest),
            },
            // A table without rows has none.
            _ => FooterForm::default(),
        };
        let footer = Footer {
            object_id: id.object_id,
            nonce: id.nonce,
            store_uuid: id.store_uuid,
            origin_shard: id.origin_shard,
            frames,
            frame_pages: totals.pages,
            filter_first,
            filter_pages_per_plane: filter_ppp,
            filter_blocks,
            filter_millibits_per_key: if rows { mb } else { 0 },
            filter_planes: u8::from(rows),
            index_levels,
            index_first,
            index_pages,
            index_root: if rows { end - 1 } else { 0 },
            entries: c.entries,
            distinct_keys: c.distinct,
            tombstones: c.tombstones,
            min_seq: c.min_seq,
            max_seq: c.max_seq,
            raw_key_bytes: c.key_bytes,
            raw_value_bytes: c.value_bytes,
            tcp_len: common_prefix(&self.smallest, &largest) as u16,
            smallest: self.smallest,
            largest,
            rd,
            codec,
            form,
            // At most one frame starts in a page.
            behind_pages: totals.pages - frames,
            note_pages,
            end_values: totals.end_values,
            end_raw_bytes: totals.end_raw,
            blocks: totals.blocks,
        };
        sink.append(&footer.encode(end, seed, k))?;
        sink.finish()?;
        Ok((sink, BuiltTable { pages, footer }))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    const ID: ObjectIdentity = ObjectIdentity {
        store_uuid: *b"frame-build-test",
        origin_shard: 0,
        object_id: 1,
        nonce: 2,
    };

    /// Fails when it has `left` pages.
    #[derive(Debug)]
    struct Pages {
        left: usize,
    }

    impl PageSink for Pages {
        fn append(&mut self, _: &PageBuf) -> Result<()> {
            self.left = self.left.checked_sub(1).ok_or(Error::Poisoned)?;
            Ok(())
        }
        fn finish(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// What it was set to last, and at most.
    #[derive(Debug, Default, Clone)]
    struct Said(Arc<Mutex<(u64, u64)>>);

    impl Said {
        fn now(&self) -> u64 {
            self.0.lock().unwrap().0
        }
        fn most(&self) -> u64 {
            self.0.lock().unwrap().1
        }
    }

    impl BuildCharge for Said {
        fn set(&mut self, bytes: u64) {
            let mut c = self.0.lock().unwrap();
            *c = (bytes, c.1.max(bytes));
        }
    }

    /// With two charges, one has the index entries, the note and the filter, the
    /// other one the rest, after every row. Both are 0 at the end, and when a write
    /// fails.
    #[test]
    fn what_stays_is_charged_apart() {
        for threads in [0, 2] {
            // Several lots are written before the one that fails.
            for left in [usize::MAX, 2_000] {
                let (working, kept) = (Said::default(), Said::default());
                let pool = (threads > 0).then(|| Arc::new(EncodePool::start(threads).unwrap()));
                // Nothing is packed, so each row takes a frame of its own.
                let o = TableOptions {
                    codec: Codec::None,
                    ..TableOptions::default()
                };
                let k = gluon_simd::kernels();
                let mut b = TableBuilder::with_pool(Pages { left }, o, ID, None, pool, k)
                    .charged_apart(Box::new(working.clone()), Box::new(kept.clone()));
                let mut got = Ok(());
                let mut held = 0;
                for i in 0..5_000u32 {
                    got = b.add(&i.to_be_bytes(), 1, Kind::Value, &[7; 2_100]);
                    if got.is_err() {
                        break;
                    }
                    held = b.frames.kept_bytes() as u64;
                    assert_eq!(kept.now(), held, "row {i}");
                    assert_eq!(working.now() + held, b.buffered_bytes(), "row {i}");
                }
                assert!(held > 0);
                if left == usize::MAX {
                    let f = b.finish().unwrap().1.footer;
                    let filter = u64::from(f.filter_pages_per_plane) * PAGE_SIZE as u64;
                    assert!(kept.most() >= held + filter);
                } else {
                    assert!(got.is_err());
                    drop(b);
                }
                assert_eq!((working.now(), kept.now()), (0, 0));
            }
        }
    }
}
