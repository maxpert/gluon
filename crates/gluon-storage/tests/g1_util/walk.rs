//! A table walk built only from G1's page-level API (`gluon_storage::page`),
//! shaped like the lab reader's `Reader::open`, `scan`, `group_at` and `get`
//! (`crates/gluon-lab/src/groups/reader.rs`), so that one set of bytes can
//! be judged by both (slice 034, acceptance 2).
//!
//! Shared by `gluon-storage/tests/g1_*.rs` (as `g1_util::walk`) and by
//! `gluon-lab/tests/g1_parity.rs` (through `#[path]`). It depends on
//! `gluon_storage` only.
//!
//! What is G1's and what is this file's:
//! - Every page-level rule is G1's: [`parse_key_page`] (header, canonical
//!   form, kinds and columns, `page_no`, `page_no + run_pages <
//!   group_pages`, large bounds), [`KeyPage::verify_run_page`],
//!   [`read_large`], and the rules between key pages and refs
//!   ([`KeyPage::check_first`], [`KeyPage::check_last`],
//!   [`KeyPage::check_after`], [`KeyPage::check_ref`]).
//! - [`Meta`] stands in for the footer, as the lab's `TableMeta` does. The
//!   checks in [`check_meta`] are the lab's `check_meta` (footer rules are
//!   G3's to own; they are here only so that the walk judges the lab's
//!   meta cases the way the lab does).
//! - The walk itself (from logical page 0, next key page at `p + 1 +
//!   run_pages`, exactly `key_pages` key pages ending at `group_pages`)
//!   and the frame class it gives every page of the group region (key page
//!   or run page; a run page is never parsed) are G3/G4 mechanics, written
//!   here the way the lab writes them.

#![allow(dead_code)]

use std::cmp::Ordering;

use gluon_storage::key::Seq;
use gluon_storage::page::{
    Cutoffs, GroupRef, KeyPage, ObjectIdentity, PAGE_SIZE, PageBuf, TableContext, ValueKind,
    ValueLoc, parse_key_page, read_large,
};
use gluon_storage::{Error, Result};

/// What the footer would carry (the lab's `TableMeta`, with the full object
/// identity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Meta {
    pub identity: ObjectIdentity,
    pub cutoffs: Cutoffs,
    pub key_pages: u32,
    pub group_pages: u32,
    pub large_pages: u32,
}

impl Meta {
    pub fn context(&self) -> TableContext {
        TableContext {
            object_id: self.identity.object_id,
            seed: self.identity.seed(),
            cutoffs: self.cutoffs,
            group_pages: self.group_pages,
            large_pages: self.large_pages,
            ilv: false,
            codec: gluon_storage::page::CodecContext::NONE,
        }
    }
}

/// One entry, its value resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: ValueKind,
    pub value: Vec<u8>,
}

fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(format!("g1 walk: {}", msg.into()))
}

/// The lab's `check_meta`: `1 ≤ key_pages ≤ group_pages ≤ 65 × key_pages`
/// and `pages.len() = group_pages + large_pages`.
pub fn check_meta(pages: usize, meta: &Meta) -> Result<()> {
    let kp = u64::from(meta.key_pages);
    let gp = u64::from(meta.group_pages);
    let lp = u64::from(meta.large_pages);
    if kp == 0 || kp > gp || gp > 65 * kp {
        return Err(corrupt(
            "meta: not 1 <= key_pages <= group_pages <= 65 x key_pages",
        ));
    }
    if pages as u64 != gp + lp {
        return Err(corrupt("meta: pages != group_pages + large_pages"));
    }
    Ok(())
}

/// An opened table: the walk found every key page.
#[derive(Debug)]
pub struct Walk<'a> {
    pages: &'a [PageBuf],
    meta: Meta,
    ctx: TableContext,
    key_pages: Vec<u32>,
    is_key: Vec<bool>,
}

impl<'a> Walk<'a> {
    /// The lab's `Reader::open`: check `meta`, then walk the key pages from
    /// logical page 0, parsing each (G1) and checking the rules between
    /// consecutive key pages (G1).
    pub fn open(pages: &'a [PageBuf], meta: Meta) -> Result<Walk<'a>> {
        check_meta(pages.len(), &meta)?;
        let ctx = meta.context();
        let group_pages = u64::from(meta.group_pages);
        let mut key_pages = Vec::new();
        let mut is_key = vec![false; meta.group_pages as usize];
        let mut prev: Option<KeyPage> = None;
        let mut p = 0u64;
        while p < group_pages {
            if key_pages.len() as u64 == u64::from(meta.key_pages) {
                return Err(corrupt("the walk finds more key pages than key_pages"));
            }
            let kp = parse_key_page(&pages[p as usize], p as u32, &ctx)?;
            // G1's parser checks `p + run_pages < group_pages`; the walk
            // relies on it and rechecks without trusting it.
            if p + u64::from(kp.run_pages()) >= group_pages {
                return Err(corrupt(format!(
                    "key page at {p}: run passes group_pages (G1's parser accepted it)"
                )));
            }
            match &prev {
                None => kp.check_first()?,
                Some(pr) => kp.check_after(pr)?,
            }
            key_pages.push(p as u32);
            is_key[p as usize] = true;
            p += 1 + u64::from(kp.run_pages());
            prev = Some(kp);
        }
        if key_pages.len() as u64 != u64::from(meta.key_pages) {
            return Err(corrupt("the walk finds fewer key pages than key_pages"));
        }
        if let Some(last) = &prev {
            last.check_last()?;
        }
        Ok(Walk {
            pages,
            meta,
            ctx,
            key_pages,
            is_key,
        })
    }

    pub fn key_page_numbers(&self) -> &[u32] {
        &self.key_pages
    }

    fn is_key_page(&self, p: u32) -> bool {
        self.is_key.get(p as usize).copied().unwrap_or(false)
    }

    /// Parses the key page at `p` (the walk's frame class must say it is
    /// one: a run page is never parsed) and resolves its group.
    fn load(&self, p: u32) -> Result<(KeyPage, Vec<Entry>)> {
        if !self.is_key_page(p) {
            return Err(corrupt(format!("page {p} is not a key page")));
        }
        let page = &self.pages[p as usize];
        let kp = parse_key_page(page, p, &self.ctx)?;
        let mut run = Vec::with_capacity(kp.run_pages() as usize * PAGE_SIZE);
        for j in 0..kp.run_pages() {
            let q = u64::from(p) + 1 + u64::from(j);
            let rp = self
                .pages
                .get(q as usize)
                .filter(|_| q < u64::from(self.meta.group_pages))
                .ok_or_else(|| corrupt(format!("group at {p}: run passes group_pages")))?;
            kp.verify_run_page(j, rp)?;
            run.extend_from_slice(rp);
        }
        let large_region = &self.pages[self.meta.group_pages as usize..];
        let mut out = Vec::with_capacity(kp.entries().len());
        for e in kp.entries() {
            let value = match e.value {
                ValueLoc::None => Vec::new(),
                ValueLoc::Inline { start, end } => page
                    .get(start..end)
                    .ok_or_else(|| corrupt("inline value outside the page (G1 accepted it)"))?
                    .to_vec(),
                ValueLoc::Run { start, end } => run
                    .get(start as usize..end as usize)
                    .ok_or_else(|| corrupt("run value outside the run (G1 accepted it)"))?
                    .to_vec(),
                ValueLoc::Large(r) => read_large(&r, large_region, &self.ctx)?,
            };
            out.push(Entry {
                key: e.key.clone(),
                seq: e.seq,
                kind: e.kind,
                value,
            });
        }
        Ok((kp, out))
    }

    /// The group whose key page is at `p`, every value read and verified.
    pub fn group(&self, p: u32) -> Result<Vec<Entry>> {
        self.load(p).map(|(_, g)| g)
    }

    fn load_at(&self, r: &GroupRef) -> Result<(KeyPage, Vec<Entry>)> {
        let (kp, g) = self.load(r.page)?;
        kp.check_ref(r)?;
        Ok((kp, g))
    }

    /// The lab's `group_at`: the group named by an index or fence entry.
    pub fn group_at(&self, r: &GroupRef) -> Result<Vec<Entry>> {
        self.load_at(r).map(|(_, g)| g)
    }

    /// Every entry in internal order.
    pub fn scan(&self) -> Result<Vec<Entry>> {
        let mut out = Vec::new();
        let mut prev: Option<KeyPage> = None;
        for &p in &self.key_pages {
            let (kp, g) = self.load(p)?;
            match &prev {
                None => kp.check_first()?,
                Some(pr) => kp.check_after(pr)?,
            }
            out.extend(g);
            prev = Some(kp);
        }
        if let Some(last) = &prev {
            last.check_last()?;
        }
        Ok(out)
    }

    /// The lab's `get`: the newest version of `key` at `snapshot`,
    /// tombstones included, through `refs`, following `CONT_NEXT` to the
    /// key page at `p + 1 + run_pages`.
    pub fn get(&self, refs: &[GroupRef], key: &[u8], snapshot: Seq) -> Result<Option<Entry>> {
        let mut k = refs.partition_point(|f| f.last_key.as_slice() < key);
        loop {
            let Some(r) = refs.get(k) else {
                return Ok(None);
            };
            let (kp, g) = self.load_at(r)?;
            for e in g {
                match e.key.as_slice().cmp(key) {
                    Ordering::Less => {}
                    Ordering::Equal if e.seq <= snapshot => return Ok(Some(e)),
                    Ordering::Equal => {}
                    Ordering::Greater => return Ok(None),
                }
            }
            let last = &kp.entries()[kp.entries().len() - 1];
            if last.key != key || !kp.cont_next() {
                return Ok(None);
            }
            let next = u64::from(r.page) + 1 + u64::from(kp.run_pages());
            k += 1;
            match refs.get(k) {
                Some(nr) if u64::from(nr.page) == next => {}
                _ => {
                    return Err(corrupt(format!(
                        "key page at {}: CONT_NEXT, but the next ref is not at {next}",
                        r.page
                    )));
                }
            }
        }
    }
}

/// The lab's `read_all`: open, scan, every group through `refs`, and a get
/// of each of the first 64 entries at the latest snapshot.
pub fn read_all(pages: &[PageBuf], meta: Meta, refs: &[GroupRef]) -> Result<()> {
    let w = Walk::open(pages, meta)?;
    let entries = w.scan()?;
    for r in refs {
        w.group_at(r)?;
    }
    for e in entries.iter().take(64) {
        w.get(refs, &e.key, gluon_storage::key::MAX_SEQ)?;
    }
    Ok(())
}

/// Open and scan only.
pub fn read_scan(pages: &[PageBuf], meta: Meta) -> Result<Vec<Entry>> {
    Walk::open(pages, meta)?.scan()
}
