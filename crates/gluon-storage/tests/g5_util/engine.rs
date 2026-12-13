//! Engine-level helpers: stores from `g4_util::Store` (one L0 table on
//! `SimFs`, reopened over `g3d_util::LogFs`), read at a gap
//! (`Options::read_gap_pages`), and the rule of [`super::expect_get`]
//! applied to `Db::get` (the filter first: a filter-negative key, or one
//! outside the table's bounds, reads nothing).

use std::collections::BTreeSet;

use gluon_storage::Db;
use gluon_storage::Options;
use gluon_storage::key::{MAX_SEQ, Seq, key_hash};
use gluon_storage::table2::page_checks;

use super::{Expect, expect_get, locate, pages_of_reads, show};
use crate::g3d_util::{LogFs, PageClass2};
use crate::g4_util::{Region, Store, get_logged, read_opts};

/// The read options of a fixture store at gap `g`: a block cache of
/// `cache` bytes.
pub fn gap_opts(cache: u64, g: u8) -> Options {
    let mut o = read_opts(cache);
    o.read_gap_pages = g;
    o
}

fn deleted(i: usize) -> bool {
    i % 17 == 9
}

/// Every eighth value 3,000 B, the rest inline: groups whose runs are a
/// few pages, more than `quarter_runs`'.
fn eighth_big(i: usize) -> usize {
    if i.is_multiple_of(8) { 3_000 } else { 100 }
}

/// Every third value 700 B, the rest inline.
fn third_runs(i: usize) -> usize {
    if i.is_multiple_of(3) { 700 } else { 100 }
}

/// Every sixteenth value 1,500 B, the rest inline: runs of one page.
fn sparse_runs(i: usize) -> usize {
    if i.is_multiple_of(16) { 1_500 } else { 100 }
}

/// Every fourth value 2,000 B, the rest inline: runs of about five pages.
fn fourth_2000(i: usize) -> usize {
    if i.is_multiple_of(4) { 2_000 } else { 100 }
}

/// Every fourth value 2,500 B, the rest inline: runs of about six pages.
fn fourth_2500(i: usize) -> usize {
    if i.is_multiple_of(4) { 2_500 } else { 100 }
}

/// The mixed store of the engine-level counts (written at the default
/// gap, so `R` = 2): groups of every run length from 0 up, among them
/// groups whose run is 1, 2, 3, 5 and 6 pages (`g` + 1 and `g` + 2 at `g` =
/// 0, 1 and 4), and groups with long runs (1,500 B values).
pub fn mixed_store(ctx: &str) -> Store {
    use crate::g4_util::{all_inline, all_run, mixed, quarter_runs};
    Store::build(
        ctx,
        &[
            Region::new("a", 600, all_inline),
            Region {
                deleted,
                ..Region::new("b", 1_200, mixed)
            },
            Region::new("c", 1_200, quarter_runs),
            Region::new("d", 1_200, third_runs),
            Region::new("e", 1_600, eighth_big),
            Region::new("f", 500, all_run),
            Region::new("g", 1_200, sparse_runs),
            Region::new("h", 800, fourth_2000),
            Region::new("i", 800, fourth_2500),
        ],
    )
}

/// Whether `Db::get(key)` reaches the store's one table: inside its
/// bounds and past its filter.
pub fn reaches_table(s: &Store, key: &[u8]) -> bool {
    let f = s.live.table.footer();
    f.smallest.as_slice() <= key
        && key <= f.largest.as_slice()
        && s.live.table.may_contain(key_hash(key))
}

/// The rule for `Db::get(key)` (or `get_at` at `snap`) on a store whose
/// cache holds `resident` of the table's pages.
pub fn engine_expect(
    s: &Store,
    key: &[u8],
    snap: Seq,
    resident: &BTreeSet<(u32, PageClass2)>,
    g: u8,
) -> Expect {
    if !reaches_table(s, key) {
        return Expect::default();
    }
    let t = &s.live.table;
    expect_get(
        &s.geo,
        t.footer().large_first,
        &locate(t, &s.geo, key, snap),
        resident,
        g,
    )
}

/// `Db::get(key)` checked against the model and the rule, exactly: its
/// reads, the cache entries it added (exactly the admitted pages: the
/// cache is large enough that nothing is evicted) and `page_checks`.
/// `resident` is the test's record of the table's resident pages; it gains
/// the admitted ones.
pub fn engine_check_get(
    db: &Db,
    log: &LogFs,
    s: &Store,
    key: &[u8],
    resident: &mut BTreeSet<(u32, PageClass2)>,
    g: u8,
    ctx: &str,
) -> Expect {
    let ctx = format!("{ctx}: get {} at gap {g}", show(key));
    let x = engine_expect(s, key, MAX_SEQ, resident, g);
    let (e0, c0) = (db.cache_entries(), page_checks());
    let reads = get_logged(db, log, s, key, &ctx);
    let (added, checks) = (db.cache_entries() - e0, page_checks() - c0);
    let reads = pages_of_reads(&reads, &ctx);
    let k = x.key_reads.min(reads.len());
    assert_eq!(
        &reads[..k],
        &x.reads[..x.key_reads],
        "{ctx}: the key-page reads; all reads {reads:?}, want {:?}",
        x.reads
    );
    let mut gv = reads[k..].to_vec();
    let mut xv = x.reads[x.key_reads..].to_vec();
    gv.sort_unstable();
    xv.sort_unstable();
    assert_eq!(
        gv, xv,
        "{ctx}: the value's reads; all reads {reads:?}, want {:?}",
        x.reads
    );
    assert_eq!(
        added,
        x.admitted.len() as u64,
        "{ctx}: cache entries added: want the admitted pages {:?} only (read-through {:?})",
        x.admitted,
        x.read_through
    );
    assert_eq!(
        checks,
        x.admitted.len() as u64,
        "{ctx}: page verifications: want one per admitted page {:?} (read-through {:?})",
        x.admitted,
        x.read_through
    );
    resident.extend(x.admitted.iter().copied());
    x
}

/// Tallies of the paths a run of checked gets took, so a test can assert
/// that its fixture reached each.
#[derive(Debug, Default, Clone, Copy)]
pub struct Paths {
    /// Cold key pages read with run pages (whole-group reads).
    pub whole_group: u64,
    /// Whole-group reads that moved read-through pages.
    pub with_read_through: u64,
    /// Cold key pages read alone (4 KiB) whose group has a run.
    pub key_alone_with_run: u64,
    /// Value reads of more than one page.
    pub multi_page_value_reads: u64,
    /// Gets that read nothing.
    pub no_read: u64,
}

impl Paths {
    pub fn add(&mut self, x: &Expect, geo: &crate::g3d_util::Geometry) {
        if x.reads.is_empty() {
            self.no_read += 1;
        }
        for (i, &(p, n)) in x.reads.iter().enumerate() {
            if i < x.key_reads {
                if n > 1 {
                    self.whole_group += 1;
                } else if geo
                    .group_at_page(p)
                    .is_some_and(|o| geo.len[o as usize] > 1)
                {
                    self.key_alone_with_run += 1;
                }
            } else if n > 1 {
                self.multi_page_value_reads += 1;
            }
        }
        if !x.read_through.is_empty() {
            self.with_read_through += 1;
        }
    }
}
