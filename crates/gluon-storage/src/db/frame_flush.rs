//! The table that a flush writes.

use std::sync::Arc;

use crate::budget::{self, Charge};
use crate::compaction::{Background, DICT_SPAN, Encode, Samples, build_path, table_meta};
use crate::compress::{
    Codec, ENC_DICT_BYTES, ENCODER_CONTEXT_BYTES, HELD_OUT_BYTES, MIN_TRAIN_BYTES,
    PREFIX_BUFFER_BYTES, PREFIX_BYTES, TRAINER_BYTES, TableEncDict,
};
use crate::error::Result;
use crate::manifest::TableMeta;
use crate::memtable::{MemValue, Memtable, entry_charge};
use crate::table::{TableBuilder, TableOptions, ValueSource};
use crate::table_base::pages::ObjectIdentity;
use crate::table_base::sink::{BuildCharge, FileSink};
use crate::table_cache::MetaCharge;

use super::{Core, FlushKeep, TableOut, flush_encode, flush_range_dels, for_each_kept};

/// A value a flush leaves in its memtable.
#[derive(Debug)]
struct LeftValue(MemValue);

impl ValueSource for LeftValue {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn read_at(&self, at: usize, out: &mut [u8]) -> Result<()> {
        let n = out.len();
        self.0.read(|v| out.copy_from_slice(&v[at..at + n]))
    }
}

/// Writes `imm` as table `n` in L0 order, keeping per user key every version above
/// `keep.oldest`, the newest at or below it, and those an iterator reads (see
/// `Core::build_l0`), and syncs it. It has its `build-` name: the caller renames it.
/// The table's identity is its number, the store's uuid and shard and its own
/// `Fs::nonce` draw. Every flush goes through here, recovery's too. What the builder
/// buffers counts against the background share while it runs.
///
/// A value over 64 KiB is not copied whole: the builder reads it out of `imm` in
/// pieces.
pub(super) fn build_table(
    out: &TableOut<'_>,
    imm: &Memtable,
    n: u64,
    keep: &FlushKeep,
) -> Result<TableMeta> {
    let id = ObjectIdentity {
        store_uuid: out.identity.store_uuid,
        origin_shard: out.identity.origin_shard,
        object_id: n,
        nonce: out.fs.nonce(),
    };
    let encode = out.encode.as_ref();
    let dict = match encode {
        Some(e) if e.dictionaries => dictionary(out, imm, e, keep.dict.take())?,
        _ => None,
    };
    let options = TableOptions {
        codec: encode.map_or(Codec::None, |_| Codec::Simdlz),
        ..TableOptions::default()
    };
    let sink = FileSink::create(out.fs, &build_path(out.dir, n))?;
    let pool = encode.and_then(|e| e.pool.clone());
    let charge = Background(Charge::new(
        out.tables.ledger(),
        budget::Kind::Background,
        0,
    ));
    // The index entries, the note and the filter grow with the memtable. The table
    // needs their like as long as it is open, so they have the room of open tables,
    // and those not in use go for them.
    let kept = MetaCharge::in_cache(out.tables);
    let mut b = TableBuilder::with_pool(sink, options, id, dict, pool, gluon_simd::kernels())
        // The filter's hashes come from the memtable at the end.
        .without_hashes()
        .charged_apart(Box::new(charge), Box::new(kept));
    let mut it = imm.flush_range();
    for_each_kept(&mut it, keep, |it, _| match it.left_value() {
        Some(v) => b.add_source(it.key(), it.seq(), Box::new(LeftValue(v))),
        None => b.add(it.key(), it.seq(), it.kind(), it.value()),
    })?;
    // Its buffers go before `finish` takes its own.
    drop(it);
    let dels = match imm.range_dels().filter(|f| !f.is_empty()) {
        Some(list) => {
            let (list, charge) = flush_range_dels(out, &list, keep)?;
            b.range_dels(Arc::clone(&list))?;
            Some((list, charge))
        }
        None => None,
    };
    // Every user key of `imm` keeps a version, so these are the table's keys.
    let (sink, meta) = b.finish_with_key_hashes(&mut |f| imm.for_each_key_hash(f))?;
    drop(sink);
    let list = dels.as_ref().map(|(l, _)| &**l);
    Ok(table_meta(id, meta.pages, &meta.footer, list))
}

impl Samples {
    /// The first values of `imm`, at most `cap` bytes; the bytes of the memtable
    /// that they stand for; and whether that is all of it.
    fn of(imm: &Memtable, cap: usize) -> Result<(Samples, u64, bool)> {
        let mut s = Samples {
            bytes: Vec::with_capacity(cap),
            ends: Vec::new(),
        };
        let (mut seen, mut ended) = (0u64, true);
        let mut it = imm.flush_range();
        while it.advance() {
            let (len, taken) = match it.left_value() {
                // A long value stays in the memtable; only its pieces are copied.
                Some(v) => (v.len(), v.read(|v| s.add(v, cap))?),
                None => (it.value().len(), s.add(it.value(), cap)),
            };
            if taken > 0 || len == 0 {
                seen += entry_charge(it.key().len(), taken) as u64;
            }
            if taken < len {
                ended = false;
                break;
            }
        }
        s.cut();
        Ok((s, seen, ended))
    }
}

impl Core {
    /// The dictionary of the newest table of L0, for a flush that starts now: the
    /// tables of flushes that follow each other share one, up to [`DICT_SPAN`] of
    /// memtables, as those of a merge do. `None`: the flush trains its own. So it does
    /// if the dictionary cannot be read; whoever reads that table reports it. Nothing is
    /// read for a flush that packs nothing or has no dictionaries.
    ///
    /// L0 has no table if a merge just took them all. So with memtables of at most half of
    /// [`DICT_SPAN`] the bytes of a flush depend on when merges end. That cannot be settled
    /// when the memtable is sealed: the table before it may not be written yet.
    pub(super) fn newest_dict(&self) -> Option<Vec<u8>> {
        let memtable = self.opts.memtable_bytes as u64;
        let most = DICT_SPAN / memtable.max(1);
        if most < 2 {
            return None;
        }
        let mode = self.write_mode;
        if !flush_encode(&self.opts, mode, None).is_some_and(|e| e.dictionaries) {
            return None;
        }
        // One flush of `most` trains, however long L0 is never empty.
        if self.state().flushed.is_multiple_of(most) {
            return None;
        }
        let version = Arc::clone(&self.current().version);
        let newest = version.levels.first()?.first()?;
        newest.table().ok()?.frame_dict().ok()?
    }
}

/// The dictionary for the table of `imm`: `before`, that of the table before it, if it
/// fits the first values, else one trained on them. Either is kept only if it saves
/// more than it costs, by the rule every table has. What this holds
/// is charged to the background share, and let go before the table is built.
fn dictionary(
    out: &TableOut<'_>,
    imm: &Memtable,
    encode: &Encode,
    before: Option<Vec<u8>>,
) -> Result<Option<Arc<TableEncDict>>> {
    let memtable = imm.approximate_bytes() as u64;
    let cap = PREFIX_BUFFER_BYTES.min(memtable) as usize;
    if cap < MIN_TRAIN_BYTES {
        return Ok(None);
    }
    let mut charge = Background(Charge::new(
        out.tables.ledger(),
        budget::Kind::Background,
        0,
    ));
    // The bytes of values in all of the memtable, from those of the samples.
    let all = |s: &Samples, seen: u64, ended: bool| {
        let all = s.bytes.len() as u64;
        if ended || memtable <= seen || seen == 0 {
            return all;
        }
        let scaled = u128::from(all) * u128::from(memtable) / u128::from(seen);
        u64::try_from(scaled).unwrap_or(u64::MAX)
    };
    let min = encode.min_value_bytes;
    if let Some(bytes) = before {
        let held = HELD_OUT_BYTES + bytes.capacity();
        charge.set(held as u64 + ENC_DICT_BYTES + ENCODER_CONTEXT_BYTES);
        let dict = Arc::new(TableEncDict::from_bytes(&bytes)?);
        drop(bytes);
        let (s, seen, ended) = Samples::of(imm, HELD_OUT_BYTES)?;
        let kept = s.keep(dict, min, |_| all(&s, seen, ended))?;
        if kept.is_some() {
            return Ok(kept);
        }
    }
    // The encoder that scores comes when the trainer and its copy of the samples are gone,
    // and holds less than they do.
    charge.set((cap + cap.min(PREFIX_BYTES)) as u64 + TRAINER_BYTES);
    let (s, seen, ended) = Samples::of(imm, cap)?;
    s.dictionary(min, |_| all(&s, seen, ended))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::budget::{Ledger, Limits};
    use crate::compress::MAX_RAW_LEN;
    use crate::db::Options;
    use crate::frame::{PIECE, SHARE};
    use crate::fs::{Fs, SimFs, SimRng};
    use crate::key::Kind;
    use crate::manifest::Identity;
    use crate::table_cache::TableCache;

    #[test]
    fn long_values_give_samples_piece_by_piece() {
        let long = vec![7u8; MAX_RAW_LEN + PIECE + 5];
        let imm = Memtable::new();
        let put = |k: &str, v: &[u8]| imm.insert(k.as_bytes(), 1, Kind::Value, v);
        put("a", &[1; 300]);
        put("b", &[2; 300]);
        put("c", &long);
        imm.insert(b"d", 1, Kind::Tombstone, b"");
        put("e", &[3; SHARE + 1]);

        // All of it: the two values of 300 bytes share a sample.
        let (s, seen, ended) = Samples::of(&imm, 1 << 20).unwrap();
        let lens: Vec<usize> = s.iter().map(<[u8]>::len).collect();
        let pieces = MAX_RAW_LEN / PIECE + 1;
        let want = [vec![600], vec![PIECE; pieces], vec![5, SHARE + 1]].concat();
        assert_eq!(lens, want);
        let sizes = [300, 300, long.len(), 0, SHARE + 1];
        let all: usize = sizes.iter().map(|&n| entry_charge(1, n)).sum();
        assert_eq!((seen, ended), (all as u64, true));

        // Room for two pieces of the long value: no more is read, nor said.
        let cap = 600 + 2 * PIECE + 100;
        let (s, seen, ended) = Samples::of(&imm, cap).unwrap();
        assert_eq!(s.bytes.len(), 600 + 2 * PIECE);
        assert_eq!(s.ends, [600, 600 + PIECE, 600 + 2 * PIECE]);
        let taken = 2 * entry_charge(1, 300) + entry_charge(1, 2 * PIECE);
        assert_eq!((seen, ended), (taken as u64, false));
    }

    /// While the dictionary of the table before is tried, the ledger has the samples, the
    /// dictionary, and the encoder that scores it.
    #[test]
    fn a_dictionary_that_is_tried_is_charged_with_its_encoder() {
        // One of 100 texts that do not pack: only a dictionary has them all.
        let mut texts = vec![0; 100 * 200];
        let mut rng = SimRng::new(7);
        texts.fill_with(|| rng.below(256) as u8);
        let imm = Memtable::new();
        for i in 0..4_000u64 {
            let text = &texts[rng.below(100) as usize * 200..][..200];
            imm.insert(&i.to_be_bytes(), i + 1, Kind::Value, text);
        }
        let encode = Encode {
            dictionaries: true,
            min_value_bytes: 32,
            target_stored: 0,
            pool: None,
        };
        let (s, ..) = Samples::of(&imm, PREFIX_BUFFER_BYTES as usize).unwrap();
        let before = s.dictionary(32, |_| 64 << 20).unwrap().expect("fixture");
        let before = before.as_bytes().to_vec();

        let opts = Options::default();
        let ledger = Arc::new(Ledger::new(Limits::of(&opts).unwrap()));
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let dir = Path::new("/a");
        let tables = TableCache::new(Arc::clone(&fs), dir.into(), Arc::clone(&ledger), 64);
        let out = TableOut {
            fs: &fs,
            dir,
            tables: &tables,
            identity: Identity {
                store_uuid: [7; 16],
                origin_shard: 0,
                writer_epoch: 0,
            },
            encode: None,
        };
        let least = (HELD_OUT_BYTES + before.len()) as u64 + ENC_DICT_BYTES + ENCODER_CONTEXT_BYTES;
        let kept = dictionary(&out, &imm, &encode, Some(before.clone())).unwrap();
        assert!(kept.expect("fixture: it is kept").as_bytes() == before);
        let peak = ledger.background_peak();
        assert!(peak >= least, "{peak} of {least}");
    }
}
