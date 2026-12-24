//! Whole tables for the table-level targets: seeds from the engine's builder, the footer page
//! encoded by hand, and the in-memory file an open reads.

use std::fmt;
use std::io;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::compress::{Packed, TableEncDict, ValueEncoder};
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimRng, WritableFile};
use gluon_storage::key::Kind;
use gluon_storage::page::{BuilderConfig, PAGE_SIZE, PageBuf, ValueLayout};
use gluon_storage::range_del::FragListBuilder;
use gluon_storage::table2::{
    DictEntry, FOOTER_MAGIC, Footer, FooterCodec, FooterForm, FooterRd, MemSink, PAGE_TYPE_FOOTER,
    TABLE_VERSION, Table2Builder, Table2Options,
};

use crate::{ID, seal, text};

/// Every SIMD level of this machine, scalar first.
pub static KERNELS: LazyLock<Vec<&'static Kernels>> = LazyLock::new(|| {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).unwrap())
        .collect()
});

/// One entry as the table stores it: a packed value's stored bytes.
pub struct Entry {
    pub key: Vec<u8>,
    pub seq: u64,
    pub value: Vec<u8>,
}

/// A table [`Table2Builder`] wrote under [`ID`].
pub struct Built {
    pub pages: Vec<PageBuf>,
    pub footer: Footer,
    pub entries: Vec<Entry>,
}

/// How the keys of a [`Shape`] look.
#[derive(Clone, Copy, PartialEq)]
enum Keys {
    /// 16 bytes with a long common prefix.
    Short,
    /// 1,000 bytes with no common prefix, so an index page holds about four.
    Long,
    /// `FF` bytes, up to 1,024 of them.
    Ff,
}

struct Shape {
    ilv: Option<u8>,
    inline_max: usize,
    keys: (Keys, u32),
    versions: u64,
    /// Longest value.
    value: u64,
    /// Values are packed, with a dictionary of this many bytes (0: none).
    codec: Option<usize>,
    range_dels: u32,
    /// Entry 1 has a value of 70,000 bytes.
    large: bool,
}

const PLAIN: Shape = Shape {
    ilv: None,
    inline_max: 512,
    keys: (Keys::Short, 60),
    versions: 1,
    value: 1500,
    codec: None,
    range_dels: 0,
    large: false,
};

const SHAPES: [Shape; 15] = [
    PLAIN,
    Shape {
        keys: (Keys::Short, 1),
        value: 30,
        ..PLAIN
    },
    Shape {
        codec: Some(5000),
        range_dels: 3,
        ..PLAIN
    },
    Shape {
        codec: Some(0),
        large: true,
        ..PLAIN
    },
    // Three index levels or more.
    Shape {
        keys: (Keys::Long, 120),
        value: 300,
        ..PLAIN
    },
    // One user key over many key pages: `CONT_PREV` and `CONT_NEXT` in the index.
    Shape {
        keys: (Keys::Ff, 3),
        versions: 60,
        range_dels: 40,
        ..PLAIN
    },
    // No entries: range tombstones only.
    Shape {
        keys: (Keys::Short, 0),
        range_dels: 700,
        ..PLAIN
    },
    Shape {
        ilv: Some(4),
        ..PLAIN
    },
    Shape {
        ilv: Some(1),
        keys: (Keys::Short, 1),
        value: 9000,
        inline_max: 0,
        ..PLAIN
    },
    Shape {
        ilv: Some(4),
        codec: Some(300),
        ..PLAIN
    },
    Shape {
        ilv: Some(16),
        codec: Some(0),
        inline_max: 0,
        value: 700,
        versions: 3,
        range_dels: 3,
        ..PLAIN
    },
    // Many levels; key pages with no own page between a carried page and its user.
    Shape {
        ilv: Some(16),
        keys: (Keys::Long, 120),
        inline_max: 64,
        value: 900,
        ..PLAIN
    },
    Shape {
        ilv: Some(4),
        keys: (Keys::Ff, 3),
        versions: 40,
        value: 6000,
        ..PLAIN
    },
    Shape {
        ilv: Some(2),
        value: 30_000,
        keys: (Keys::Short, 25),
        large: true,
        ..PLAIN
    },
    // Values so short that most key pages list many tags.
    Shape {
        ilv: Some(8),
        inline_max: 0,
        value: 40,
        keys: (Keys::Short, 400),
        ..PLAIN
    },
];

fn build(shape: &Shape, seed: u64) -> Built {
    let mut rng = SimRng::new(seed);
    let options = Table2Options {
        groups: BuilderConfig {
            inline_max: shape.inline_max,
            value_layout: match shape.ilv {
                Some(max_back) => ValueLayout::Interleaved { max_back },
                None => ValueLayout::Runs,
            },
            ..BuilderConfig::default()
        },
        ..Table2Options::default()
    };
    let mut b = Table2Builder::new(MemSink::default(), options, ID).unwrap();
    let mut enc = ValueEncoder::with_level(SimdLevel::Scalar).unwrap();
    let dict = shape
        .codec
        .filter(|&n| n > 0)
        .map(|n| TableEncDict::from_bytes(&text(&mut rng, n)).unwrap());
    if let Some(d) = &dict {
        b.set_dictionary(d.as_bytes()).unwrap();
    }
    let mut entries = Vec::new();
    for i in 0..shape.keys.1 {
        let key = match shape.keys.0 {
            Keys::Short => format!("user{:012}", i * 7).into_bytes(),
            Keys::Long => {
                let mut k = vec![b'k'; 1000];
                k[..2].copy_from_slice(&(i as u16 * 301).to_be_bytes());
                k
            }
            Keys::Ff => vec![0xFF; [1, 500, 1024][i as usize]],
        };
        for v in 0..shape.versions {
            let seq = 1000 * u64::from(i % 5 + 1) - v;
            let mut value = Vec::new();
            if i % 7 == 5 {
                b.add(&key, seq, Kind::Tombstone, &[]).unwrap();
            } else {
                let n = 9 + rng.below(shape.value) as usize;
                value = text(&mut rng, if shape.large && i == 1 { 70_000 } else { n });
                let mut stored = Vec::new();
                if shape.codec.is_some()
                    && value.len() <= 65_536
                    && let Packed::Stored(_) = enc.pack(&value, dict.as_ref(), 0, &mut stored)
                {
                    b.add_packed(&key, seq, &stored).unwrap();
                    value = stored;
                } else {
                    b.add(&key, seq, Kind::Value, &value).unwrap();
                }
            }
            entries.push(Entry {
                key: key.clone(),
                seq,
                value,
            });
        }
    }
    if shape.range_dels > 0 {
        let n = shape.range_dels;
        let mut l = FragListBuilder::with_capacity(n as usize, 2 * n as usize, 32 * n as usize);
        for i in 0..n {
            let end = format!("user{:012}", 10 * i + 5).into_bytes();
            let end = (i + 1 < n).then_some(&end[..]);
            let start = format!("user{:012}", 10 * i).into_bytes();
            l.push(&start, end, &[50 + u64::from(i), 7]).unwrap();
        }
        b.range_dels(Arc::new(l.finish())).unwrap();
    }
    let (sink, meta) = b.finish().unwrap();
    let last = sink.pages.len() - 1;
    assert!(
        footer_page(&meta.footer, last as u32) == sink.pages[last],
        "footer_page is not the builder's"
    );
    Built {
        pages: sink.pages,
        footer: meta.footer,
        entries,
    }
}

/// Tables of several shapes: runs and interleaved, with and without the codec, dictionaries
/// and range deletes, one key, many index levels, no entries.
pub static TABLES: LazyLock<Vec<Built>> = LazyLock::new(|| {
    (SHAPES.iter().zip(100..))
        .map(|(s, seed)| build(s, seed))
        .collect()
});

/// `f` as the sealed footer page at `page_no`, by the offsets of FORMAT.md
/// §5.2: a second encoder, so an accepted page can be compared with what was
/// parsed from it.
pub fn footer_page(f: &Footer, page_no: u32) -> PageBuf {
    let mut b = [0u8; PAGE_SIZE];
    let mut put = |at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
    put(0x00, &FOOTER_MAGIC);
    put(0x08, &TABLE_VERSION.to_le_bytes());
    let flags = u32::from(f.rd.is_some())
        | u32::from(f.ilv_map_pages > 0) << 1
        | u32::from(f.form.id != 0) << 2
        | u32::from(f.form.settled) << 3;
    put(0x0C, &flags.to_le_bytes());
    put(0x20, &f.store_uuid);
    put(
        0x60,
        &[f.filter_planes, u8::from(f.entries > 0), f.index_levels, 0],
    );
    put(0xF0, &[f.codec.dicts.len() as u8, f.codec.codec_mask]);
    for (at, v) in [
        (0x30, f.origin_shard),
        (0x34, f.key_pages),
        (0x38, f.group_pages),
        (0x3C, f.large_first),
        (0x40, f.large_pages),
        (0x50, f.filter_first),
        (0x54, f.filter_pages_per_plane),
        (0x58, f.filter_blocks),
        (0x5C, f.filter_millibits_per_key),
        (0x64, f.index_first),
        (0x68, f.index_pages),
        (0x6C, f.index_root),
        (0xE8, f.codec.dict_first),
        (0xEC, f.codec.dict_pages),
        (0xF4, f.ilv_map_pages),
    ] {
        put(at, &v.to_le_bytes());
    }
    for (at, v) in [
        (0x10, f.object_id),
        (0x18, f.nonce),
        (0x70, f.entries),
        (0x78, f.distinct_keys),
        (0x80, f.tombstones),
        (0x88, f.min_seq),
        (0x90, f.max_seq),
        (0x98, f.raw_key_bytes),
        (0xA0, f.raw_value_bytes),
        (0xB0, f.run_value_bytes),
        (0xB8, f.large_value_bytes),
        (0xF8, f.codec.packed_raw_bytes),
        (0x980, f.form.id),
    ] {
        put(at, &v.to_le_bytes());
    }
    for (at, v) in [
        (0xA8, f.smallest.len() as u16),
        (0xAA, f.largest.len() as u16),
        (0xAC, f.tcp_len),
        (0xC0, f.inline_max),
        (0xC2, f.old_inline_max),
    ] {
        put(at, &v.to_le_bytes());
    }
    if let Some(rd) = &f.rd {
        put(0xC4, &rd.pages.to_le_bytes());
        put(0xC8, &rd.fragments.to_le_bytes());
        put(0xCC, &rd.seqs.to_le_bytes());
        put(0xD0, &rd.min_seq.to_le_bytes());
        put(0xD8, &rd.max_seq.to_le_bytes());
        put(0xE0, &rd.key_bytes.to_le_bytes());
    }
    put(0x100, &f.smallest);
    put(0x500, &f.largest);
    for (i, d) in f.codec.dicts.iter().enumerate() {
        put(0x900 + 16 * i, &d.dict_id.to_le_bytes());
        put(0x908 + 16 * i, &d.first.to_le_bytes());
        put(0x90C + 16 * i, &d.len.to_le_bytes());
    }
    seal(&mut b, page_no, PAGE_TYPE_FOOTER);
    b
}

/// The fields of a footer page as they are, with no check but the bounds of the page: key
/// lengths are cut at 1,024 and the directory at 8 entries.
pub fn raw_footer(b: &PageBuf) -> Footer {
    let u16_at = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes(*b[at..].first_chunk().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(*b[at..].first_chunk().unwrap());
    let key = |len: usize, at: usize| b[at..at + usize::from(u16_at(len)).min(1024)].to_vec();
    Footer {
        object_id: u64_at(0x10),
        nonce: u64_at(0x18),
        store_uuid: *b[0x20..].first_chunk().unwrap(),
        origin_shard: u32_at(0x30),
        key_pages: u32_at(0x34),
        group_pages: u32_at(0x38),
        large_first: u32_at(0x3C),
        large_pages: u32_at(0x40),
        filter_first: u32_at(0x50),
        filter_pages_per_plane: u32_at(0x54),
        filter_blocks: u32_at(0x58),
        filter_millibits_per_key: u32_at(0x5C),
        filter_planes: b[0x60],
        index_levels: b[0x62],
        index_first: u32_at(0x64),
        index_pages: u32_at(0x68),
        index_root: u32_at(0x6C),
        entries: u64_at(0x70),
        distinct_keys: u64_at(0x78),
        tombstones: u64_at(0x80),
        min_seq: u64_at(0x88),
        max_seq: u64_at(0x90),
        raw_key_bytes: u64_at(0x98),
        raw_value_bytes: u64_at(0xA0),
        tcp_len: u16_at(0xAC),
        run_value_bytes: u64_at(0xB0),
        large_value_bytes: u64_at(0xB8),
        inline_max: u16_at(0xC0),
        old_inline_max: u16_at(0xC2),
        smallest: key(0xA8, 0x100),
        largest: key(0xAA, 0x500),
        rd: (b[0x0C] & 1 != 0).then(|| FooterRd {
            pages: u32_at(0xC4),
            fragments: u32_at(0xC8),
            seqs: u32_at(0xCC),
            min_seq: u64_at(0xD0),
            max_seq: u64_at(0xD8),
            key_bytes: u64_at(0xE0),
        }),
        ilv_map_pages: u32_at(0xF4),
        codec: FooterCodec {
            dict_first: u32_at(0xE8),
            dict_pages: u32_at(0xEC),
            codec_mask: b[0xF1],
            packed_raw_bytes: u64_at(0xF8),
            dicts: (0..usize::from(b[0xF0]).min(8))
                .map(|i| DictEntry {
                    dict_id: u64_at(0x900 + 16 * i),
                    first: u32_at(0x908 + 16 * i),
                    len: u32_at(0x90C + 16 * i),
                })
                .collect(),
        },
        form: FooterForm {
            id: u64_at(0x980),
            settled: b[0x0C] & 8 != 0,
        },
    }
}

/// A file of `head` (logical pages from 0) and `tail` (logical pages from `tail_first`), which
/// ends with `tail`. A read of a page neither holds is an error.
pub struct MemFile {
    pub head: &'static [PageBuf],
    pub tail_first: u32,
    pub tail: Vec<PageBuf>,
}

impl fmt::Debug for MemFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MemFile")
    }
}

impl ReadableFile for MemFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        assert!(
            offset.is_multiple_of(PAGE_SIZE as u64) && buf.len().is_multiple_of(PAGE_SIZE),
            "a read of parts of pages"
        );
        assert!(
            offset + buf.len() as u64 <= self.len(),
            "a read past the file"
        );
        let first = offset as usize / PAGE_SIZE;
        for (no, out) in (first..).zip(buf.chunks_exact_mut(PAGE_SIZE)) {
            let page = self.head.get(no).or_else(|| {
                no.checked_sub(self.tail_first as usize)
                    .and_then(|i| self.tail.get(i))
            });
            out.copy_from_slice(page.ok_or_else(|| io::Error::other("a page not held"))?);
        }
        Ok(())
    }

    fn len(&self) -> u64 {
        (u64::from(self.tail_first) + self.tail.len() as u64) * PAGE_SIZE as u64
    }
}

/// A file of `pages` pages that holds only its footer. Any other read is recorded and refused
/// before its buffer exists, so a table of 2^32 pages costs nothing.
pub struct FooterOnly {
    pub pages: u32,
    pub footer: PageBuf,
    /// The `(offset, length)` of each refused read.
    pub refused: Mutex<Vec<(u64, u64)>>,
}

impl fmt::Debug for FooterOnly {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FooterOnly")
    }
}

impl FooterOnly {
    fn refuse(&self, offset: u64, len: usize) -> io::Error {
        self.refused.lock().unwrap().push((offset, len as u64));
        io::Error::other("only the footer is held")
    }
}

impl ReadableFile for FooterOnly {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        if offset + PAGE_SIZE as u64 == self.len() && buf.len() == PAGE_SIZE {
            buf.copy_from_slice(&self.footer);
            return Ok(());
        }
        Err(self.refuse(offset, buf.len()))
    }

    fn read_block(&self, offset: u64, len: usize, _: Option<BlockBuf>) -> io::Result<BlockBuf> {
        Err(self.refuse(offset, len))
    }

    fn len(&self) -> u64 {
        u64::from(self.pages) * PAGE_SIZE as u64
    }
}

/// A file system of one file, whatever the path, open for reading only.
#[derive(Debug)]
pub struct OneFile<F>(pub Arc<F>);

fn read_only<T>() -> io::Result<T> {
    Err(io::Error::from(io::ErrorKind::Unsupported))
}

impl<F: ReadableFile + 'static> Fs for OneFile<F> {
    fn create_dir_all(&self, _: &Path) -> io::Result<()> {
        read_only()
    }
    fn create(&self, _: &Path) -> io::Result<Box<dyn WritableFile>> {
        read_only()
    }
    fn open(&self, _: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(self.0.clone())
    }
    fn rename(&self, _: &Path, _: &Path) -> io::Result<()> {
        read_only()
    }
    fn remove(&self, _: &Path) -> io::Result<()> {
        read_only()
    }
    fn list(&self, _: &Path) -> io::Result<Vec<String>> {
        read_only()
    }
    fn sync_dir(&self, _: &Path) -> io::Result<()> {
        read_only()
    }
    fn exists(&self, _: &Path) -> bool {
        true
    }
    fn nonce(&self) -> u64 {
        0
    }
    fn lock(&self, _: &Path) -> io::Result<Box<dyn FileLock>> {
        read_only()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use gluon_storage::table2::parse_footer;

    use super::*;

    /// Every valid combination of the four footer flags: the engine reads back
    /// the fields `footer_page` wrote, and so does `raw_footer`.
    #[test]
    fn footer_pages_round_trip_with_every_valid_flag_combination() {
        let mut seen = BTreeSet::new();
        for t in TABLES.iter() {
            let pages = t.pages.len() as u32;
            let mut f = t.footer.clone();
            for (id, settled) in [(0, false), (0x0123_4567_89AB_CDEF, false), (u64::MAX, true)] {
                f.form = FooterForm { id, settled };
                let clean = f.tombstones == 0 && f.distinct_keys == f.entries && f.rd.is_none();
                if (id != 0 && f.entries == 0) || (settled && !clean) {
                    continue;
                }
                let page = footer_page(&f, pages - 1);
                assert_eq!(parse_footer(&page, pages, &ID).unwrap(), f);
                assert_eq!(raw_footer(&page), f);
                seen.insert(page[0x0C]);
            }
        }
        // `SETTLED` (8) only with `FORM` (4) and without `HAS_RANGE_DELS` (1).
        let valid = (0..16).filter(|b| b & 8 == 0 || b & 5 == 4);
        assert_eq!(seen, valid.collect());
    }
}
