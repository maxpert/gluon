//! The footer of a table: its fields, their places and the rules between them.

use gluon_simd::Kernels;

use super::filter::FILTER_SLOTS_PER_PLANE;
use super::pages::*;
use super::range_dels::{RD_MIN_RECORD, RD_USED_MAX};
use crate::coding::{get_u16, get_u32, get_u64};
use crate::error::{Error, Result, Unknown};
use crate::frame::{MAX_BLOCKS, MAX_ROWS};
use crate::key::{MAX_KEY_LEN, MAX_SEQ, Seq};
use crate::range_del::FragList;

/// The magic of a footer.
pub const MAGIC: [u8; 8] = *b"GLUONTB3";
/// Its version.
pub const VERSION: u32 = 8;

/// The decoded footer page. Offsets:
///
/// ```text
/// 0x00 [8] magic "GLUONTB3"   0x08 u32 version = 8   0x0C u32 flags
/// 0x10 u64 object_id          0x18 u64 nonce          0x20 [16] store_uuid
/// 0x30 u32 origin_shard       0x34 u32 frames         0x38 u32 frame_pages
/// 0x3C u32 behind_pages       0x40 u32 note_pages     0x44 [12] 0
/// 0x50 u32 filter_first       0x54 u32 filter_pages_per_plane
/// 0x58 u32 filter_blocks      0x5C u32 filter_millibits_per_key
/// 0x60 u8 filter_planes   0x61 u8 filter_hash     0x62 u8 index_levels   0x63 u8 0
/// 0x64 u32 index_first        0x68 u32 index_pages    0x6C u32 index_root
/// 0x70 u64 entries            0x78 u64 distinct_keys  0x80 u64 tombstones
/// 0x88 u64 min_seq            0x90 u64 max_seq
/// 0x98 u64 raw_key_bytes      0xA0 u64 raw_value_bytes
/// 0xA8 u16 smallest_len       0xAA u16 largest_len    0xAC u16 tcp_len    0xAE u16 0
/// 0xB0 u64 end_values         0xB8 u64 end_raw_bytes  0xC0 u32 0
/// 0xC4 u32 rd_pages           0xC8 u32 rd_fragments   0xCC u32 rd_seqs
/// 0xD0 u64 rd_min_seq         0xD8 u64 rd_max_seq     0xE0 u64 rd_key_bytes
/// 0xE8 u32 dict_first         0xEC u32 dict_pages
/// 0xF0 u8 dict_count          0xF1 u8 codec_mask      0xF2 u16 0
/// 0xF4 u32 blocks             0xF8 u64 packed_raw_bytes
/// 0x100 smallest key          0x500 largest key
/// 0x900 8 x { u64 dict_id, u32 first, u32 len }       0x980 u64 form id
/// every other byte up to 0xFE8 zero
/// trailer: page_type 6, page_no = the object's last page
/// ```
///
/// `flags`: bit 0 `HAS_RANGE_DELS` ([`Footer::rd`], whose fields are 0 without
/// it), bits 2 `FORM` and 3 `SETTLED` ([`Footer::form`]). `filter_hash` is 1, or 0 in a table with no
/// entries, which has no filter.
///
/// Values the writer gives: `entries`, `tombstones`, `raw_key_bytes` (the
/// sum of every entry's key length) and `raw_value_bytes` (the sum of every
/// value's length) count entries; `distinct_keys` counts user keys;
/// `smallest` and `largest` are the first and last user keys; `tcp_len` is
/// their common prefix length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Footer {
    pub object_id: u64,
    pub nonce: u64,
    pub store_uuid: [u8; 16],
    pub origin_shard: u32,
    /// Frames, and the pages they take.
    pub frames: u32,
    pub frame_pages: u32,
    /// Pages in which no frame starts: at most one starts in a page.
    pub behind_pages: u32,
    /// Pages of the note.
    pub note_pages: u32,
    /// End values, at most one for each frame, and their bytes.
    pub end_values: u64,
    pub end_raw_bytes: u64,
    /// Value blocks of all frames, without the end values.
    pub blocks: u32,
    pub filter_first: u32,
    pub filter_pages_per_plane: u32,
    pub filter_blocks: u32,
    pub filter_millibits_per_key: u32,
    pub filter_planes: u8,
    pub index_levels: u8,
    pub index_first: u32,
    pub index_pages: u32,
    pub index_root: u32,
    pub entries: u64,
    pub distinct_keys: u64,
    pub tombstones: u64,
    pub min_seq: Seq,
    pub max_seq: Seq,
    pub raw_key_bytes: u64,
    pub raw_value_bytes: u64,
    pub tcp_len: u16,
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    /// `Some` exactly when flag bit 0 `HAS_RANGE_DELS` is set.
    pub rd: Option<FooterRd>,
    /// The codec fields and the dictionary directory. All zero
    /// (`FooterCodec::default()`) on a table written with codec 0 everywhere,
    /// whose footer is then byte-identical to one written with no codec.
    pub codec: FooterCodec,
    /// How the table was written; all zero when the writer did not say.
    pub form: FooterForm,
}

impl Footer {
    /// The seed of the checksums of the table's pages.
    pub(crate) fn seed(&self) -> u64 {
        ObjectIdentity {
            store_uuid: self.store_uuid,
            origin_shard: self.origin_shard,
            object_id: self.object_id,
            nonce: self.nonce,
        }
        .seed()
    }

    /// The footer page at `page_no`, sealed under the object's seed. The caller
    /// checked the key lengths (at most 1,024 bytes).
    pub(crate) fn encode(&self, page_no: u32, seed: u64, k: &Kernels) -> PageBuf {
        let mut b = [0u8; PAGE_SIZE];
        b[..8].copy_from_slice(&MAGIC);
        put32(&mut b, F_VERSION, VERSION);
        put32(
            &mut b,
            F_FLAGS,
            (u32::from(self.rd.is_some()) * FLAG_HAS_RANGE_DELS)
                | (u32::from(self.form.id != 0) * FLAG_FORM)
                | (u32::from(self.form.settled) * FLAG_SETTLED),
        );
        put64(&mut b, F_FORM, self.form.id);
        put64(&mut b, F_OBJECT_ID, self.object_id);
        put64(&mut b, F_NONCE, self.nonce);
        b[F_UUID..F_UUID + 16].copy_from_slice(&self.store_uuid);
        put32(&mut b, F_SHARD, self.origin_shard);
        put32(&mut b, F_FRAMES, self.frames);
        put32(&mut b, F_FRAME_PAGES, self.frame_pages);
        put32(&mut b, F_BEHIND_PAGES, self.behind_pages);
        put32(&mut b, F_NOTE_PAGES, self.note_pages);
        put64(&mut b, F_END_VALUES, self.end_values);
        put64(&mut b, F_END_RAW, self.end_raw_bytes);
        put32(&mut b, F_BLOCKS, self.blocks);
        put32(&mut b, F_FILTER_FIRST, self.filter_first);
        put32(&mut b, F_FILTER_PPP, self.filter_pages_per_plane);
        put32(&mut b, F_FILTER_BLOCKS, self.filter_blocks);
        put32(&mut b, F_FILTER_MILLIBITS, self.filter_millibits_per_key);
        b[F_FILTER_PLANES] = self.filter_planes;
        // An entry-free table has no filter.
        b[F_FILTER_HASH] = if self.entries == 0 {
            0
        } else {
            FILTER_HASH_XXH3
        };
        b[F_INDEX_LEVELS] = self.index_levels;
        put32(&mut b, F_INDEX_FIRST, self.index_first);
        put32(&mut b, F_INDEX_PAGES, self.index_pages);
        put32(&mut b, F_INDEX_ROOT, self.index_root);
        put64(&mut b, F_ENTRIES, self.entries);
        put64(&mut b, F_DISTINCT, self.distinct_keys);
        put64(&mut b, F_TOMBSTONES, self.tombstones);
        put64(&mut b, F_MIN_SEQ, self.min_seq);
        put64(&mut b, F_MAX_SEQ, self.max_seq);
        put64(&mut b, F_RAW_KEY, self.raw_key_bytes);
        put64(&mut b, F_RAW_VALUE, self.raw_value_bytes);
        put16(&mut b, F_SMALLEST_LEN, self.smallest.len() as u16);
        put16(&mut b, F_LARGEST_LEN, self.largest.len() as u16);
        put16(&mut b, F_TCP_LEN, self.tcp_len);
        if let Some(rd) = &self.rd {
            put32(&mut b, F_RD_PAGES, rd.pages);
            put32(&mut b, F_RD_FRAGMENTS, rd.fragments);
            put32(&mut b, F_RD_SEQS, rd.seqs);
            put64(&mut b, F_RD_MIN_SEQ, rd.min_seq);
            put64(&mut b, F_RD_MAX_SEQ, rd.max_seq);
            put64(&mut b, F_RD_KEY_BYTES, rd.key_bytes);
        }
        // Every codec field is 0 on a codec-0 table, whose footer is then
        // byte-identical. The directory has at most 8 entries (the builder
        // writes one).
        let c = &self.codec;
        put32(&mut b, F_DICT_FIRST, c.dict_first);
        put32(&mut b, F_DICT_PAGES, c.dict_pages);
        b[F_DICT_COUNT] = c.dicts.len().min(MAX_DICTS) as u8;
        b[F_CODEC_MASK] = c.codec_mask;
        put64(&mut b, F_PACKED_RAW, c.packed_raw_bytes);
        for (i, d) in c.dicts.iter().take(MAX_DICTS).enumerate() {
            let at = F_DICT_DIR + DICT_ENTRY_LEN * i;
            put64(&mut b, at, d.dict_id);
            put32(&mut b, at + 8, d.first);
            put32(&mut b, at + 12, d.len);
        }
        b[F_SMALLEST..F_SMALLEST + self.smallest.len()].copy_from_slice(&self.smallest);
        b[F_LARGEST..F_LARGEST + self.largest.len()].copy_from_slice(&self.largest);
        seal(&mut b, self.object_id, page_no, PAGE_TYPE_FOOTER, seed, k);
        b
    }

    /// Checks the footer of a table of `pages` pages.
    pub(crate) fn parse(
        b: &PageBuf,
        pages: u32,
        id: &ObjectIdentity,
        k: &Kernels,
    ) -> Result<Footer> {
        let no = pages
            .checked_sub(1)
            .ok_or_else(|| corrupt("a table of 0 pages"))?;
        if let Some(e) = newer_footer(b, no, id, k) {
            return Err(e);
        }
        let (seed, oid) = (id.seed(), id.object_id);
        check_trailer(b, seed, oid, no, PAGE_TYPE_FOOTER, "footer", k)?;
        let bad = |m: &str| Err(corrupt(format!("footer: {m}")));
        if b[..8] != MAGIC {
            return bad("magic");
        }
        let flags = get_u32(b, F_FLAGS);
        let form = FooterForm {
            id: get_u64(b, F_FORM),
            settled: flags & FLAG_SETTLED != 0,
        };
        if (flags & FLAG_FORM != 0) != (form.id != 0) || (form.settled && form.id == 0) {
            return bad("the form and its flags");
        }
        let mut store_uuid = [0u8; 16];
        store_uuid.copy_from_slice(&b[F_UUID..F_UUID + 16]);
        if get_u64(b, F_OBJECT_ID) != oid
            || get_u64(b, F_NONCE) != id.nonce
            || store_uuid != id.store_uuid
            || get_u32(b, F_SHARD) != id.origin_shard
        {
            return bad("it names another table");
        }
        let key = |len: usize, at: usize| {
            let n = usize::from(get_u16(b, len));
            let zeros = n <= MAX_KEY_LEN && zero(k, &b[at + n..at + MAX_KEY_LEN]);
            zeros.then(|| b[at..at + n].to_vec())
        };
        let (Some(smallest), Some(largest)) = (
            key(F_SMALLEST_LEN, F_SMALLEST),
            key(F_LARGEST_LEN, F_LARGEST),
        ) else {
            return bad("the length of a key, or a byte after it");
        };
        let dict_count = usize::from(b[F_DICT_COUNT]);
        if dict_count > MAX_DICTS {
            return bad("more than 8 dictionaries");
        }
        let has_rd = flags & FLAG_HAS_RANGE_DELS != 0;
        let rd_end = if has_rd { F_RESERVED_E8 } else { F_RESERVED_C4 };
        for (from, to) in [
            (F_RESERVED_44, F_FILTER_FIRST),
            (F_RESERVED_63, F_INDEX_FIRST),
            (F_RESERVED_AE, F_END_VALUES),
            (F_RESERVED_C0, F_RESERVED_C4),
            (rd_end, F_DICT_FIRST),
            (F_RESERVED_F2, F_BLOCKS),
            (F_DICT_DIR + DICT_ENTRY_LEN * dict_count, F_FORM),
            (F_FORM + 8, PAYLOAD_END),
        ] {
            if !zero(k, &b[from..to]) {
                return bad("a reserved byte is not 0");
            }
        }
        let codec = parse_footer_codec(b, dict_count).map_err(corrupt)?;
        let f = Footer {
            object_id: oid,
            nonce: id.nonce,
            store_uuid,
            origin_shard: id.origin_shard,
            frames: get_u32(b, F_FRAMES),
            frame_pages: get_u32(b, F_FRAME_PAGES),
            behind_pages: get_u32(b, F_BEHIND_PAGES),
            note_pages: get_u32(b, F_NOTE_PAGES),
            end_values: get_u64(b, F_END_VALUES),
            end_raw_bytes: get_u64(b, F_END_RAW),
            blocks: get_u32(b, F_BLOCKS),
            filter_first: get_u32(b, F_FILTER_FIRST),
            filter_pages_per_plane: get_u32(b, F_FILTER_PPP),
            filter_blocks: get_u32(b, F_FILTER_BLOCKS),
            filter_millibits_per_key: get_u32(b, F_FILTER_MILLIBITS),
            filter_planes: b[F_FILTER_PLANES],
            index_levels: b[F_INDEX_LEVELS],
            index_first: get_u32(b, F_INDEX_FIRST),
            index_pages: get_u32(b, F_INDEX_PAGES),
            index_root: get_u32(b, F_INDEX_ROOT),
            entries: get_u64(b, F_ENTRIES),
            distinct_keys: get_u64(b, F_DISTINCT),
            tombstones: get_u64(b, F_TOMBSTONES),
            min_seq: get_u64(b, F_MIN_SEQ),
            max_seq: get_u64(b, F_MAX_SEQ),
            raw_key_bytes: get_u64(b, F_RAW_KEY),
            raw_value_bytes: get_u64(b, F_RAW_VALUE),
            tcp_len: get_u16(b, F_TCP_LEN),
            smallest,
            largest,
            rd: has_rd.then(|| FooterRd {
                pages: get_u32(b, F_RD_PAGES),
                fragments: get_u32(b, F_RD_FRAGMENTS),
                seqs: get_u32(b, F_RD_SEQS),
                min_seq: get_u64(b, F_RD_MIN_SEQ),
                max_seq: get_u64(b, F_RD_MAX_SEQ),
                key_bytes: get_u64(b, F_RD_KEY_BYTES),
            }),
            codec,
            form,
        };
        f.check(b[F_FILTER_HASH], pages).map_err(corrupt)?;
        Ok(f)
    }

    /// The rules between the fields. The sections must tile the file, which
    /// bounds every number of pages by its length.
    fn check(&self, filter_hash: u8, pages: u32) -> std::result::Result<(), &'static str> {
        let f = self;
        fn u(n: impl Into<u64>) -> u64 {
            n.into()
        }
        if let Some(rd) = &f.rd {
            check_footer_rd(rd)?;
        }
        let rd_pages = f.rd.as_ref().map_or(0, |r| u(r.pages));
        if f.entries == 0 {
            // Range tombstones and nothing else.
            let numbers = [
                u(f.frames),
                u(f.frame_pages),
                u(f.behind_pages),
                u(f.note_pages),
                f.end_values,
                f.end_raw_bytes,
                u(f.blocks),
                u(f.filter_first),
                u(f.filter_pages_per_plane),
                u(f.filter_blocks),
                u(f.filter_millibits_per_key),
                u(f.filter_planes),
                u(filter_hash),
                u(f.index_levels),
                u(f.index_pages),
                u(f.index_root),
                f.distinct_keys,
                f.tombstones,
                f.min_seq,
                f.max_seq,
                f.raw_key_bytes,
                f.raw_value_bytes,
                u(f.tcp_len),
                (f.smallest.len() + f.largest.len()) as u64,
                u(f.codec.codec_mask),
                f.form.id,
            ];
            if rd_pages == 0 || numbers.iter().any(|&n| n != 0) {
                return Err("footer: a table without rows has a field of one with rows");
            }
            if u(f.index_first) != rd_pages || rd_pages + 1 != u(pages) {
                return Err("footer: the sections do not tile the file");
            }
            return Ok(());
        }
        if f.frames == 0 || u(f.frames) + u(f.behind_pages) != u(f.frame_pages) {
            return Err("footer: the numbers of the frames and their pages");
        }
        if u(f.blocks) > u(f.frames) * MAX_BLOCKS as u64 {
            return Err("footer: more value blocks than its frames can have");
        }
        if (f.end_values > 0) != (f.note_pages > 0)
            || (f.behind_pages > 0 && f.end_values == 0)
            || f.end_values > u(f.frames)
            || f.end_raw_bytes < f.end_values
            || f.end_raw_bytes > f.raw_value_bytes
            || (f.end_values == 0 && f.end_raw_bytes != 0)
        {
            return Err("footer: the numbers of the end values");
        }
        if filter_hash != FILTER_HASH_XXH3
            || !matches!(f.filter_planes, 1 | 2 | 4)
            || f.filter_blocks == 0
            || u(f.filter_pages_per_plane)
                != u(f.filter_blocks).div_ceil(u(FILTER_SLOTS_PER_PLANE) * u(f.filter_planes))
        {
            return Err("footer: the filter");
        }
        let c = &f.codec;
        let dict_first = if c.dict_pages > 0 { f.frame_pages } else { 0 };
        let filter_first = u(f.frame_pages) + u(c.dict_pages);
        let index_first = filter_first
            + u(f.filter_planes) * u(f.filter_pages_per_plane)
            + rd_pages
            + u(f.note_pages);
        if c.dict_first != dict_first
            || u(f.filter_first) != filter_first
            || u(f.index_first) != index_first
            || f.index_levels == 0
            || u(f.index_pages) < u(f.index_levels)
            || u(f.index_root) + 1 != index_first + u(f.index_pages)
            || index_first + u(f.index_pages) + 1 != u(pages)
        {
            return Err("footer: the sections do not tile the file");
        }
        // Key blocks may be all that is packed.
        if (c.codec_mask == 0 && c.packed_raw_bytes != 0) || c.packed_raw_bytes > f.raw_value_bytes
        {
            return Err("footer: the bytes of the packed blocks");
        }
        if f.entries < u(f.frames)
            || f.entries > MAX_ROWS as u64 * u(f.frames)
            || f.distinct_keys == 0
            || f.distinct_keys > f.entries
            || f.tombstones > f.entries
            || f.raw_key_bytes > f.entries.saturating_mul(MAX_KEY_LEN as u64)
        {
            return Err("footer: the numbers of rows and keys");
        }
        if f.form.settled && (f.tombstones != 0 || f.distinct_keys != f.entries || f.rd.is_some()) {
            return Err("footer: settled, with a tombstone or a second version of a key");
        }
        if f.smallest > f.largest
            || usize::from(f.tcp_len) != common_prefix(&f.smallest, &f.largest)
            || f.min_seq > f.max_seq
            || f.max_seq > MAX_SEQ
        {
            return Err("footer: the bounds of the keys or sequence numbers");
        }
        Ok(())
    }
}

/// How a compaction wrote its output, so that a later one knows whether a
/// rewrite would clean up anything (`compaction::moves`). Flag bit 2 `FORM` with
/// the `u64` at `0x980`, and flag bit 3 `SETTLED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FooterForm {
    /// The hash of the options that shape a table's bytes
    /// (`compaction::form_id`). Non-zero exactly when `FORM` is set.
    pub id: u64,
    /// Written with nothing below it, when no reader could read at a sequence
    /// below its newest: one version per key, no tombstone of either kind,
    /// and seq 0 everywhere with `lean_pages`. Only with `id`.
    pub settled: bool,
}

/// The footer's codec fields. `0xE8` `dict_first`, `0xEC` `dict_pages`, `0xF0`
/// `dict_count` (the directory's length), `0xF1` `codec_mask`, `0xF2..0xF4`
/// zero (`0xF4` is `blocks`), `0xF8` `packed_raw_bytes`, and from
/// `0x900` the directory, `dict_count × { u64 dict_id, u32 first, u32 len }`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FooterCodec {
    /// `frame_pages` when `dict_pages > 0`, else 0.
    pub dict_first: u32,
    /// Pages of the dictionary region, at most 128.
    pub dict_pages: u32,
    /// Bit 5 set exactly when some key block, value block or piece is
    /// packed; other bits 0.
    pub codec_mask: u8,
    /// The raw bytes of every packed value block and piece; 0
    /// when `codec_mask` is 0.
    pub packed_raw_bytes: u64,
    /// The directory: entry `i` is slot `i + 1`. At most 8.
    pub dicts: Vec<DictEntry>,
}

/// One entry of the footer's dictionary directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictEntry {
    /// XXH3-64 of the dictionary's `len` bytes, seed `SEED_FILE`.
    pub dict_id: u64,
    /// Its first page, relative to the region's first page.
    pub first: u32,
    /// Its length in bytes, `1..=65,535`.
    pub len: u32,
}

/// The footer's range-tombstone fields, `0xC4..0xE8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FooterRd {
    pub pages: u32,
    pub fragments: u32,
    pub seqs: u32,
    pub min_seq: Seq,
    pub max_seq: Seq,
    pub key_bytes: u64,
}

pub(crate) const F_VERSION: usize = 0x08;
pub(crate) const F_FLAGS: usize = 0x0C;
pub(crate) const F_OBJECT_ID: usize = 0x10;
pub(crate) const F_NONCE: usize = 0x18;
pub(crate) const F_UUID: usize = 0x20;
pub(crate) const F_SHARD: usize = 0x30;
pub(crate) const F_FRAMES: usize = 0x34;
pub(crate) const F_FRAME_PAGES: usize = 0x38;
pub(crate) const F_BEHIND_PAGES: usize = 0x3C;
pub(crate) const F_NOTE_PAGES: usize = 0x40;
pub(crate) const F_RESERVED_44: usize = 0x44;
pub(crate) const F_FILTER_FIRST: usize = 0x50;
pub(crate) const F_FILTER_PPP: usize = 0x54;
pub(crate) const F_FILTER_BLOCKS: usize = 0x58;
pub(crate) const F_FILTER_MILLIBITS: usize = 0x5C;
pub(crate) const F_FILTER_PLANES: usize = 0x60;
pub(crate) const F_FILTER_HASH: usize = 0x61;
pub(crate) const F_INDEX_LEVELS: usize = 0x62;
pub(crate) const F_RESERVED_63: usize = 0x63;
pub(crate) const F_INDEX_FIRST: usize = 0x64;
pub(crate) const F_INDEX_PAGES: usize = 0x68;
pub(crate) const F_INDEX_ROOT: usize = 0x6C;
pub(crate) const F_ENTRIES: usize = 0x70;
pub(crate) const F_DISTINCT: usize = 0x78;
pub(crate) const F_TOMBSTONES: usize = 0x80;
pub(crate) const F_MIN_SEQ: usize = 0x88;
pub(crate) const F_MAX_SEQ: usize = 0x90;
pub(crate) const F_RAW_KEY: usize = 0x98;
pub(crate) const F_RAW_VALUE: usize = 0xA0;
pub(crate) const F_SMALLEST_LEN: usize = 0xA8;
pub(crate) const F_LARGEST_LEN: usize = 0xAA;
pub(crate) const F_TCP_LEN: usize = 0xAC;
pub(crate) const F_RESERVED_AE: usize = 0xAE;
pub(crate) const F_END_VALUES: usize = 0xB0;
pub(crate) const F_END_RAW: usize = 0xB8;
pub(crate) const F_RESERVED_C0: usize = 0xC0;
pub(crate) const F_RESERVED_C4: usize = 0xC4;
/// The range-tombstone fields, all 0 unless flag bit 0 is set.
pub(crate) const F_RD_PAGES: usize = 0xC4;
pub(crate) const F_RD_FRAGMENTS: usize = 0xC8;
pub(crate) const F_RD_SEQS: usize = 0xCC;
pub(crate) const F_RD_MIN_SEQ: usize = 0xD0;
pub(crate) const F_RD_MAX_SEQ: usize = 0xD8;
pub(crate) const F_RD_KEY_BYTES: usize = 0xE0;
pub(crate) const F_RESERVED_E8: usize = 0xE8;
/// The codec fields, `0xE8..0xF2`, then `0xF2..0xF4` zero; `packed_raw_bytes`
/// at `0xF8`; the dictionary directory from `0x900` (16 bytes an entry, zero
/// after it).
pub(crate) const F_DICT_FIRST: usize = 0xE8;
pub(crate) const F_DICT_PAGES: usize = 0xEC;
pub(crate) const F_DICT_COUNT: usize = 0xF0;
pub(crate) const F_CODEC_MASK: usize = 0xF1;
pub(crate) const F_RESERVED_F2: usize = 0xF2;
pub(crate) const F_BLOCKS: usize = 0xF4;
pub(crate) const F_PACKED_RAW: usize = 0xF8;
pub(crate) const F_DICT_DIR: usize = 0x900;
/// Bytes of one directory entry: `u64 dict_id`, `u32 first`, `u32 len`.
pub(crate) const DICT_ENTRY_LEN: usize = 16;
/// `FooterForm::id`, right after the directory's 8 places.
pub(crate) const F_FORM: usize = F_DICT_DIR + DICT_ENTRY_LEN * MAX_DICTS;
/// The most pages of the dictionary region (8 × 16).
pub(crate) const MAX_DICT_PAGES: u32 = 128;
/// Footer flag bit 0, `HAS_RANGE_DELS`.
pub(crate) const FLAG_HAS_RANGE_DELS: u32 = 1;
/// Footer flag bit 2, `FORM`.
pub(crate) const FLAG_FORM: u32 = 4;
/// Footer flag bit 3, `SETTLED`.
pub(crate) const FLAG_SETTLED: u32 = 8;
const FLAGS: u32 = FLAG_HAS_RANGE_DELS | FLAG_FORM | FLAG_SETTLED;

pub(crate) const F_SMALLEST: usize = 0x100;
pub(crate) const F_LARGEST: usize = 0x500;
/// `filter_hash`: XXH3-64 with `SEED_TABLE` (`key_hash`).
pub(crate) const FILTER_HASH_XXH3: u8 = 1;

/// The footer's codec fields and directory (`dict_count` already bounded by 8,
/// the bytes after the directory checked zero), with the rules that need no
/// other field: `codec_mask` 0 implies every codec field 0, and only bit 5 may
/// be set; `dict_count` is 0 exactly when `dict_pages` is 0, `dict_pages ≤ 128`,
/// and a dictionary needs the mask; the entries tile the region in order from
/// page 0 to `dict_pages`, `1 ≤ len ≤ 65,535`, with distinct ids.
pub(crate) fn parse_footer_codec(
    b: &PageBuf,
    dict_count: usize,
) -> std::result::Result<FooterCodec, &'static str> {
    let codec_mask = b[F_CODEC_MASK];
    let c = FooterCodec {
        dict_first: get_u32(b, F_DICT_FIRST),
        dict_pages: get_u32(b, F_DICT_PAGES),
        codec_mask,
        packed_raw_bytes: get_u64(b, F_PACKED_RAW),
        dicts: (0..dict_count)
            .map(|i| {
                let at = F_DICT_DIR + DICT_ENTRY_LEN * i;
                DictEntry {
                    dict_id: get_u64(b, at),
                    first: get_u32(b, at + 8),
                    len: get_u32(b, at + 12),
                }
            })
            .collect(),
    };
    if codec_mask & !CODEC_MASK_SIMDLZ != 0 {
        return Err("codec_mask has a bit other than bit 5");
    }
    if codec_mask == 0
        && (c.dict_first != 0 || c.dict_pages != 0 || dict_count != 0 || c.packed_raw_bytes != 0)
    {
        return Err("codec_mask 0 with a non-zero codec field");
    }
    if (dict_count == 0) != (c.dict_pages == 0) || c.dict_pages > MAX_DICT_PAGES {
        return Err("dict_count 0 without dict_pages 0, or dict_pages above 128");
    }
    // In order, from page 0, each `ceil(len / 4,096)` pages, ending at
    // `dict_pages` (at most 8 × 16 pages: no sum overflows).
    let mut next = 0u32;
    for (i, d) in c.dicts.iter().enumerate() {
        if d.len == 0 || d.len as usize > crate::compress::MAX_DICT_LEN {
            return Err("a dictionary len outside 1..=65,535");
        }
        if d.first != next {
            return Err("the directory does not tile the dictionary region");
        }
        next += d.len.div_ceil(PAGE_SIZE as u32);
        if c.dicts[..i].iter().any(|e| e.dict_id == d.dict_id) {
            return Err("two directory entries share a dict_id");
        }
    }
    if next != c.dict_pages {
        return Err("the directory does not end at dict_pages");
    }
    Ok(c)
}

/// The range tombstone bounds of a flagged footer's fields: `rd_pages >= 1`,
/// `rd_fragments >= 1`, `rd_seqs >= rd_fragments`; with `cap = rd_pages ×
/// 4,064`, `rd_fragments × 11`, `rd_seqs × 8` and `rd_key_bytes` each at most
/// `cap`, and `rd_key_bytes + 8 rd_seqs + 3 rd_fragments <= cap` (in `u64`,
/// which cannot overflow: each term is checked against `cap < 2^44` first); `1
/// <= rd_min_seq <= rd_max_seq <= MAX_SEQ`.
pub(crate) fn check_footer_rd(rd: &FooterRd) -> std::result::Result<(), &'static str> {
    if rd.pages == 0 || rd.fragments == 0 || rd.seqs < rd.fragments {
        return Err(
            "range tombstones: rd_pages or rd_fragments is 0, or rd_seqs below rd_fragments",
        );
    }
    let cap = u64::from(rd.pages) * RD_USED_MAX as u64;
    let (frags, seqs) = (u64::from(rd.fragments), u64::from(rd.seqs));
    if frags * RD_MIN_RECORD > cap
        || seqs * 8 > cap
        || rd.key_bytes > cap
        || rd.key_bytes + 8 * seqs + 3 * frags > cap
    {
        return Err("range tombstones: the totals do not fit rd_pages");
    }
    if rd.min_seq == 0 || rd.min_seq > rd.max_seq || rd.max_seq > MAX_SEQ {
        return Err("range tombstones: not 1 <= rd_min_seq <= rd_max_seq <= MAX_SEQ");
    }
    Ok(())
}

/// A table's extended bounds `(smallest, largest, bound_flags)` from its
/// footer and its fragments. `smallest` is the lower of the first point key
/// and the first fragment's start. With `p` the last point key and `e` the
/// last fragment's end: an unbounded last fragment gives `("", 2)`; `e > p`,
/// or no entries, `(e, 1)` (exclusive); otherwise `(p, 0)` (`e = p` among
/// them: the fragment does not hold `p`). Without fragments (`None` or empty):
/// the point bounds, inclusive.
pub fn extended_bounds(footer: &Footer, frags: Option<&FragList>) -> (Vec<u8>, Vec<u8>, u8) {
    let points = (footer.entries > 0).then_some((&footer.smallest[..], &footer.largest[..]));
    let Some((l, last)) = frags.and_then(|l| Some((l, l.len().checked_sub(1)?))) else {
        return (footer.smallest.clone(), footer.largest.clone(), 0);
    };
    let first = l.start(0);
    let smallest = match points {
        Some((s, _)) if s < first => s,
        _ => first,
    }
    .to_vec();
    match (l.end(last), points) {
        (None, _) => (smallest, Vec::new(), 2),
        (Some(e), None) => (smallest, e.to_vec(), 1),
        (Some(e), Some((_, p))) if e > p => (smallest, e.to_vec(), 1),
        (Some(_), Some((_, p))) => (smallest, p.to_vec(), 0),
    }
}

/// Repair: the identity footer page `b` names in its own bytes (store uuid,
/// shard, object id, nonce), unverified. A manifest-lost repair seals-checks
/// the footer under it (`parse_footer`).
pub(crate) fn footer_identity(b: &PageBuf) -> ObjectIdentity {
    let mut store_uuid = [0u8; 16];
    store_uuid.copy_from_slice(&b[F_UUID..F_UUID + 16]);
    ObjectIdentity {
        store_uuid,
        origin_shard: get_u32(b, F_SHARD),
        object_id: get_u64(b, F_OBJECT_ID),
        nonce: get_u64(b, F_NONCE),
    }
}

/// What another version wrote in a footer whose magic and checksum hold.
#[cold]
pub(crate) fn newer_footer(
    b: &PageBuf,
    no: u32,
    id: &ObjectIdentity,
    k: &Kernels,
) -> Option<Error> {
    let ours = sealed_ok(b, id.seed(), k)
        && trailer_names(b, id.object_id, no, PAGE_TYPE_FOOTER)
        && b[..8] == MAGIC;
    if !ours {
        return None;
    }
    let (version, flags, mask) = (get_u32(b, F_VERSION), get_u32(b, F_FLAGS), b[F_CODEC_MASK]);
    let (what, found, supported) = if version != VERSION {
        ("table version", version, VERSION)
    } else if flags & !FLAGS != 0 {
        ("table flags", flags, FLAGS)
    } else if unknown_codec(b[T_CODEC]) {
        ("footer codec", b[T_CODEC].into(), CODEC_SIMDLZ.into())
    } else if mask & !CODEC_MASK_SIMDLZ != 0 {
        ("table codec mask", mask.into(), CODEC_MASK_SIMDLZ.into())
    } else {
        return None;
    };
    let u = Unknown {
        what,
        found: found.into(),
        supported: supported.into(),
    };
    Some(u.error())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range_del::FragListBuilder;
    use crate::table::{TableBuilder, TableOptions};
    use crate::table_base::sink::MemSink;

    const ID: ObjectIdentity = ObjectIdentity {
        store_uuid: *b"frame-footertest",
        origin_shard: 0,
        object_id: 9,
        nonce: 5,
    };

    /// A table of range tombstones alone, which has no frames.
    fn footer() -> (PageBuf, u32) {
        let mut b = TableBuilder::new(MemSink::default(), TableOptions::default(), ID, None);
        let mut list = FragListBuilder::with_capacity(1, 1, 2);
        list.push(b"a", Some(b"c"), &[7]).unwrap();
        b.range_dels(std::sync::Arc::new(list.finish())).unwrap();
        let (sink, meta) = b.finish().unwrap();
        assert_eq!(sink.pages.len(), meta.pages as usize);
        (sink.pages[sink.pages.len() - 1], meta.pages)
    }

    #[test]
    fn every_other_version_is_refused_by_name() {
        let k = gluon_simd::kernels();
        let (good, pages) = footer();
        assert_eq!(good.len(), PAGE_SIZE);
        assert_eq!(
            (&good[..8], get_u32(&good, F_VERSION)),
            (&b"GLUONTB3"[..], 8)
        );
        Footer::parse(&good, pages, &ID, k).unwrap();
        for v in [0, 1, 5, 6, 7, 9] {
            let mut b = good;
            put32(&mut b, F_VERSION, v);
            seal(&mut b, 9, pages - 1, PAGE_TYPE_FOOTER, ID.seed(), k);
            match Footer::parse(&b, pages, &ID, k) {
                Err(Error::UnsupportedVersion {
                    what,
                    found,
                    supported,
                    ..
                }) => assert_eq!((what, found, supported), ("table version", v.into(), 8)),
                other => panic!("version {v}: {other:?}"),
            }
        }
    }
}
