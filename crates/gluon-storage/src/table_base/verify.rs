//! What `Db::verify` checks a table file with: the reader of
//! its pages, where problems go, what it learned, and the checks of the filter
//! and the dictionaries.

use std::path::PathBuf;
use std::sync::Arc;

use gluon_simd::Kernels;

use super::dict::check_dict_bytes;
use super::filter::check_filter_page;
use super::footer::{Footer, footer_identity};
use super::pages::*;
use crate::error::{Error, Result};
use crate::fs::{BlockBuf, ReadableFile};
use crate::range_del::FragList;

/// The most pages [`verify_table`] reads at once from the frames
/// and the filter (1 MiB: `verify::SCRATCH_BYTES`).
pub(crate) const VERIFY_CHUNK_PAGES: u32 = 256;

/// Where [`verify_table`] reports.
pub(crate) trait VerifySink {
    /// One problem, `offset` bytes into the table when there is one.
    fn problem(&mut self, kind: crate::verify::ProblemKind, offset: Option<u64>, detail: String);
    /// `bytes` more read from the table.
    fn read(&mut self, bytes: u64);
    /// From now on, the table's checks hold `bytes` beside the scratch
    /// (the range-tombstone section and index pages read whole, and the
    /// structures decoded from them): the caller charges them, until the
    /// next call or the table's end.
    fn charge_meta(&mut self, bytes: u64);
    /// A dictionary that does not match its id.
    fn dictionary(
        &mut self,
        offset: Option<u64>,
        detail: String,
        fault: crate::verify::DictionaryFault,
    );
    /// From now on, the table's codec checks hold `bytes` (its dictionaries,
    /// and one packed value, stored and decoded) beside the scratch and
    /// `charge_meta`'s bytes.
    fn charge_codec(&mut self, bytes: u64);
    /// The open options' `min_value_bytes`, the floor
    /// [`EntryCounts::raw_fallback_values`] is counted against.
    fn min_value_bytes(&self) -> usize;
}

/// For the verify report: one table's values by where they are, counted over the
/// frames that verified.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct EntryCounts {
    /// The values in value blocks, those of 0 bytes too.
    pub block_values: u64,
    pub end_values: u64,
    /// Raw values of a table with codec 5 above
    /// the open options' `min_value_bytes` and at most `MAX_RAW_LEN`
    /// bytes: candidates the writer stored raw (a table records no
    /// candidate floor).
    pub raw_fallback_values: u64,
    /// The stored bytes of the packed blocks and pieces.
    pub packed_stored_bytes: u64,
}

/// What [`verify_table`] learned from the table's own bytes.
#[derive(Debug, Default)]
pub(crate) struct TableFacts {
    /// Distinct pages read and checked.
    pub pages: u64,
    /// The footer, when it verified.
    pub footer: Option<Footer>,
    /// The range-tombstone list, when the footer has a section and it
    /// decoded.
    pub frags: Option<Arc<FragList>>,
    /// The packed values that decoded.
    pub packed_values: u64,
    /// The rows of the frames that verified.
    pub entry_counts: EntryCounts,
}

/// Logical page `p`'s byte offset.
pub(crate) fn page_off(p: u32) -> Option<u64> {
    Some(u64::from(p) * PAGE_SIZE as u64)
}

/// The pages a verify reads: one reused buffer of at most
/// [`VERIFY_CHUNK_PAGES`] pages, and which pages were read.
pub(crate) struct VerifyReader<'f> {
    pub(crate) file: &'f dyn ReadableFile,
    pub(crate) buf: Option<BlockBuf>,
    /// The buffer holds logical pages `first..first + n`.
    pub(crate) first: u32,
    pub(crate) n: u32,
    /// One bit per page of the table: read at least once.
    pub(crate) seen: Vec<u64>,
    pub(crate) bytes: u64,
}

impl VerifyReader<'_> {
    /// Makes pages `start..start + need` resident, reading from `start` up
    /// to `end` (at most [`VERIFY_CHUNK_PAGES`] pages, or `need`).
    pub(crate) fn ensure(&mut self, start: u32, need: u32, end: u32) -> Result<()> {
        let (s, e) = (u64::from(start), u64::from(start) + u64::from(need));
        if self.buf.is_some()
            && s >= u64::from(self.first)
            && e <= u64::from(self.first) + u64::from(self.n)
        {
            return Ok(());
        }
        let n = end.saturating_sub(start).min(VERIFY_CHUNK_PAGES).max(need);
        let spare = self.buf.take();
        let b = self
            .file
            .read_block(s * PAGE_SIZE as u64, n as usize * PAGE_SIZE, spare)?;
        if b.len() != n as usize * PAGE_SIZE {
            return Err(corrupt("a short read"));
        }
        self.buf = Some(b);
        self.first = start;
        self.n = n;
        self.bytes += u64::from(n) * PAGE_SIZE as u64;
        for p in s..s + u64::from(n) {
            if let Some(w) = self.seen.get_mut((p / 64) as usize) {
                *w |= 1 << (p % 64);
            }
        }
        Ok(())
    }

    /// Resident page `p`.
    pub(crate) fn page(&self, p: u32) -> Option<&PageBuf> {
        let i = p.checked_sub(self.first).filter(|&i| i < self.n)? as usize;
        self.buf.as_deref()?.as_chunks::<PAGE_SIZE>().0.get(i)
    }

    /// Resident pages `p..p + n`.
    pub(crate) fn pages(&self, p: u32, n: usize) -> Option<&[PageBuf]> {
        let i = p.checked_sub(self.first)? as usize;
        self.buf
            .as_deref()?
            .as_chunks::<PAGE_SIZE>()
            .0
            .get(i..i.checked_add(n)?)
    }

    /// Counts pages `first..first + n`, which the caller read itself.
    pub(crate) fn saw(&mut self, first: u32, n: u32) {
        self.bytes += u64::from(n) * PAGE_SIZE as u64;
        for p in first..first.saturating_add(n) {
            if let Some(w) = self.seen.get_mut((p / 64) as usize) {
                *w |= 1 << (p % 64);
            }
        }
    }

    pub(crate) fn pages_seen(&self) -> u64 {
        self.seen.iter().map(|w| u64::from(w.count_ones())).sum()
    }
}

/// The table's checks went as far as they could: the reason they stopped
/// was reported.
pub(crate) struct Stop;

/// Reports page `no` of a table a newer build wrote, once, and ends the
/// table's walk: its other rules are not this build's to check.
pub(crate) fn newer_page_stop(
    sink: &mut dyn VerifySink,
    e: Error,
    object_id: u64,
    no: u32,
) -> Stop {
    let e = e.in_file(|| PathBuf::from(format!("{object_id:016x}.gtb")));
    sink.problem(
        crate::verify::ProblemKind::UnsupportedVersion,
        page_off(no),
        e.to_string(),
    );
    Stop
}

/// Reports an I/O error reading the table (`Missing` for `NotFound`,
/// `Mismatch` for a short file, else `Structure`) and stops its checks.
pub(crate) fn io_stop(sink: &mut dyn VerifySink, e: &Error, at: Option<u64>) -> Stop {
    use crate::verify::ProblemKind as P;
    let kind = match e {
        Error::Io(io) if io.kind() == std::io::ErrorKind::UnexpectedEof => P::Mismatch,
        Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound => P::Missing,
        _ => P::Structure,
    };
    sink.problem(kind, at, format!("reading the table: {e}"));
    Stop
}

/// The filter of the table with footer `f`, page by page.
pub(crate) fn verify_filter(
    f: &Footer,
    seed: u64,
    k: &Kernels,
    rd: &mut VerifyReader<'_>,
    sink: &mut dyn VerifySink,
) -> std::result::Result<(), Stop> {
    use crate::verify::ProblemKind as P;
    let ppp = f.filter_pages_per_plane;
    let end = f.filter_first + u32::from(f.filter_planes) * ppp;
    for p in 0..u32::from(f.filter_planes) {
        for q in 0..ppp {
            let no = f.filter_first + p * ppp + q;
            rd.ensure(no, 1, end)
                .map_err(|e| io_stop(sink, &e, page_off(no)))?;
            let b = rd.page(no).ok_or(Stop)?;
            if !sealed_ok(b, seed, k) {
                sink.problem(
                    P::Checksum,
                    page_off(no),
                    format!("filter page at {no}: checksum mismatch"),
                );
            } else if let Err(e) = check_filter_page(f, b, p, q, seed, k) {
                sink.problem(P::Structure, page_off(no), e.to_string());
            }
        }
    }
    Ok(())
}

/// The dictionaries of a table whose `codec_mask` is not 0, each checked once.
pub(crate) struct CodecCheck {
    /// `dicts[s]` is slot `s`'s dictionary (slot 0: none); `None` when it
    /// failed its check (its values are not decoded: the problem named the slot).
    pub(crate) dicts: Vec<Option<crate::compress::TableDict>>,
    /// The dictionaries' bytes, charged while the table is checked.
    pub(crate) dict_bytes: u64,
}

impl CodecCheck {
    /// `None` on a codec-0 table. Reads and checks each slot's dictionary
    /// against its id, reporting a failure with its slot and page.
    pub(crate) fn load(
        f: &Footer,
        rd: &mut VerifyReader<'_>,
        k: &Kernels,
        sink: &mut dyn VerifySink,
    ) -> std::result::Result<Option<CodecCheck>, Stop> {
        use crate::verify::{Canary as V, DictionaryFault, planted as vplanted};
        let c = &f.codec;
        if c.codec_mask == 0 {
            return Ok(None);
        }
        let mut dicts = Vec::with_capacity(c.dicts.len() + 1);
        dicts.push(Some(crate::compress::TableDict::none()));
        let mut dict_bytes = 0u64;
        let region_end = c.dict_first.saturating_add(c.dict_pages);
        for (i, d) in c.dicts.iter().enumerate() {
            // At most 8 slots.
            let slot = (i + 1) as u16;
            let len = d.len as usize;
            let n = len.div_ceil(PAGE_SIZE) as u32;
            let first = c.dict_first.saturating_add(d.first);
            rd.ensure(first, n, region_end)
                .map_err(|e| io_stop(sink, &e, page_off(first)))?;
            let Some(pages) = rd.pages(first, n as usize) else {
                return Err(Stop);
            };
            let buf = pages.as_flattened();
            let checked = if vplanted(V::SkipsDictCheck) {
                Ok(())
            } else {
                check_dict_bytes(buf, d, k)
            };
            let dict = checked
                .and_then(|()| {
                    crate::compress::TableDict::new(buf.get(..len).unwrap_or_default())
                        .map_err(|_| (0, "not a dictionary simdlz takes"))
                })
                .map_err(|(rel, why)| {
                    let page = first.saturating_add(rel);
                    sink.dictionary(
                        page_off(page),
                        format!("dictionary slot {slot} at page {page}: {why}"),
                        DictionaryFault { page, slot },
                    );
                });
            if dict.is_ok() {
                dict_bytes += d.len as u64;
            }
            dicts.push(dict.ok());
        }
        sink.charge_codec(dict_bytes);
        Ok(Some(CodecCheck { dicts, dict_bytes }))
    }
}

/// `Db::verify`: checks every byte of table `file` (`pages` pages, its length
/// checked by the caller) under the manifest's `identity`, reporting each
/// problem to `sink` and going on past it where the format lets it. Reads
/// through `scratch` (taken and given back), at most [`VERIFY_CHUNK_PAGES`]
/// pages at a time, but for the section, index and note, read whole.
///
/// The footer's checksum is checked here (one that verifies only under the
/// identity its own bytes name is `Mismatch`), all else by
/// [`crate::table::check`]. Another version's table is `UnsupportedVersion`.
pub(crate) fn verify_table(
    file: &Arc<dyn ReadableFile>,
    pages: u32,
    identity: &ObjectIdentity,
    k: &'static Kernels,
    scratch: &mut Option<BlockBuf>,
    sink: &mut dyn VerifySink,
) -> TableFacts {
    let mut rd = VerifyReader {
        file: &**file,
        buf: scratch.take(),
        first: 0,
        n: 0,
        seen: vec![0u64; (pages as usize).div_ceil(64)],
        bytes: 0,
    };
    let mut facts = TableFacts::default();
    let _ = verify_inner(file, pages, identity, k, &mut rd, sink, &mut facts);
    sink.read(rd.bytes);
    facts.pages = rd.pages_seen();
    *scratch = rd.buf.take();
    facts
}

#[allow(clippy::too_many_arguments)]
fn verify_inner(
    file: &Arc<dyn ReadableFile>,
    pages: u32,
    identity: &ObjectIdentity,
    k: &'static Kernels,
    rd: &mut VerifyReader<'_>,
    sink: &mut dyn VerifySink,
    facts: &mut TableFacts,
) -> std::result::Result<(), Stop> {
    use crate::verify::ProblemKind as P;

    // The footer.
    let Some(footer_no) = pages.checked_sub(1) else {
        sink.problem(P::Mismatch, None, "an empty table".into());
        return Err(Stop);
    };
    rd.ensure(footer_no, 1, pages)
        .map_err(|e| io_stop(sink, &e, page_off(footer_no)))?;
    let fp = *rd.page(footer_no).ok_or(Stop)?;
    let seed = identity.seed();
    if !sealed_ok(&fp, seed, k) {
        // Its own identity: the footer's object_id, nonce, uuid and shard.
        let own = footer_identity(&fp);
        if own != *identity && sealed_ok(&fp, own.seed(), k) {
            sink.problem(
                P::Mismatch,
                page_off(footer_no),
                format!(
                    "the footer is sealed for object {} nonce {:#x}, the manifest records \
                     object {} nonce {:#x} (or another store or shard)",
                    own.object_id, own.nonce, identity.object_id, identity.nonce
                ),
            );
        } else {
            sink.problem(
                P::Checksum,
                page_off(footer_no),
                format!("footer at {footer_no}: checksum mismatch"),
            );
        }
        return Err(Stop);
    }
    crate::table::check::check_table(file, &fp, pages, identity, k, rd, sink, facts)
}
