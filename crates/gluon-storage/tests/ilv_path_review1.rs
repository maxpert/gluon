//! Slices IL5-IL8, review round 1 (design 06 revision 7, §I.3.2, §I.4.3):
//! red tests for the review's findings on the ILV read paths.
//!
//! - **Finding 1 (major), the span cap and the first group's carried
//!   page.** Ruling: the carried page counts toward a span read's 64
//!   pages. A span read is whole groups, so when a group's own length and
//!   its carried page pass 64 pages together, the span holds the group
//!   from its key page and the carried page is read apart (one page,
//!   counted by `table2::ilv_carried_reads_apart`, §I.3.2).
//!   - Fixture A (`max_back` 16): K0 p0 one 5,000 B value (pages 1-2,
//!     page 2 partial at 904); K1-K15 p3-p17 inline values only; K16 p18
//!     four 65,000 B values: base 2, head 904, 64 covered pages, 63 own
//!     pages (p19-p81). The group is 64 pages; with its carried page 65.
//!   - Fixture B (`max_back` 4): the same shape with 3 inline groups: K4
//!     p6, base 2, 63 own pages (p7-p69).
//!   - Tests: `table_iter_seek_reads_the_carried_page_apart` (fixture A,
//!     `Table2::iter`, a seek into K16: one 64-page read and page 2 alone;
//!     today `[(2, 80)]`), `table_iter_full_scans_cap_every_read` (fixture
//!     A, `Table2::iter` forward and reverse), `db_uncached_scans_cap_every_read`
//!     (fixtures A and B through an uncached `Db`: full forward and
//!     reverse scans and a seek into the big group; fixture B's seek reads
//!     `[(2, 68)]` today), and `uncached_iterator_charge_within_runs_plus_items`
//!     (fixture A: after a seek into K16, forward and in reverse, the
//!     uncached `DbIter`'s metadata charge is at most a runs iterator's on
//!     the same entries plus §I.4.3's per-iterator items, 5,192 B).
//!   - The expected reads follow slice 041's adaptive rule as
//!     `tests/ilv_scan_reads.rs` does, with the carried page counted:
//!     [`fwd_steps`] and [`rev_steps`]. A step whose span would pass 64
//!     pages only through its first group's carried page is two reads, in
//!     either order: the group from its key page, and the carried page.
//! - **Finding 2 (minor), the reverse memo's generation.**
//!   `reverse_uncached_scan_hashes_once_per_buffer`
//!   (`named::uncached_rehash_rev`; also run with `IlvStaleMemo` planted
//!   by `tests/ilv_read_canary.rs`).
//! - **Finding 3 (minor), I8 on the cached gather path.**
//!   `cached_gather_finds_i8_on_every_scan`: the disagreement fixture
//!   (`named::disagreement`'s: K2's `rhash[0]` for page 2 changed and K2
//!   resealed) scanned twice through one shared `PageCache` with
//!   `Table2::iter_cached`, forward and (a fresh cache) in reverse: the
//!   second scan finds the key pages and page 2 cached, and must still be
//!   `Corruption` (§I.3.2: "A different hash is a memo miss; the page is
//!   then hashed and fails (I8)").
//! - **Finding 4 (minor), `move_key_page` reads the carried page twice.**
//!   `shell_boundary_carried_page_read_once`: a shell (no block cache)
//!   whose index level 0 page boundary falls at group A, whose 600 B value
//!   lies wholly in carried page `c` (the last own page of the group
//!   before it, on the previous level 0 page); the next group B continues
//!   `c` (head 1,504) with one own page. Level 0's walk sees `c` for
//!   neither, so A reads it apart. Stepping through A and B reads `c` from
//!   the file once; the window's value-page hashes are at least the reads
//!   of `c` plus B's own page (every byte lent from B's key slot was
//!   hashed) and at most 3. A planted fault flips a byte of `c` in every
//!   read of it after the first: no wrong value is lent.
//!
//! Ambiguity (written down, not decided here): §I.3.2 says a carried page
//! the walk cannot see "is read apart: one extra one-page read, counted",
//! per span start; it does not say that a second group naming the same
//! page may not read it again. The brief's rule ("`c` is read from the
//! file once across A and B") is what finding 4 pins.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_path_review1`.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_path_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::table2::{PageCache, Table2, ilv_carried_reads_apart};
use gluon_storage::{Db, DbIter, IterOptions};
use ilv_path_util::*;

/// A span read's page cap (§I.3.2, slice 041), the carried page included.
const CAP: u32 = 64;

/// §I.4.3's per-iterator ILV items: the memo (2 × 32 B), the hole mask
/// (8 B), the seek key (up to 1,024 B) and the carried-page buffer (4 KiB).
const ITEMS: u64 = 2 * 32 + 8 + 1024 + 4096;

fn apart() -> u64 {
    ilv_carried_reads_apart()
}

// ───────────────────────────── fixtures A and B ─────────────────────────────

/// K0 one 5,000 B value; `inline` groups of inline values; then a group
/// of four 65,000 B values.
fn big_ins(inline: usize) -> Vec<In> {
    let mut spec: Vec<Vec<(usize, usize)>> = vec![vec![(0, 5000)]];
    spec.extend(inline_groups(inline));
    spec.push(vec![(0, 65_000), (1, 65_000), (2, 65_000), (3, 65_000)]);
    groups(&spec, 0x1158_0001)
}

/// The big group's ordinal in a fixture with `inline` inline groups.
fn big(inline: usize) -> usize {
    inline + 1
}

/// Fixture A (`inline` 15, `max_back` 16) or B (`inline` 3, `max_back`
/// 4), flushed as one L0 table, its layout asserted.
fn fx_big(inline: usize, max_back: u8) -> Fx {
    let name = if inline == 15 {
        "fixture A"
    } else {
        "fixture B"
    };
    let fx = Fx::build(name, &big_ins(inline), base_opts(ilv(max_back)), false);
    let k = (inline + 3) as u32;
    let mut want: Vec<(u32, u32)> = vec![(0, 2)];
    want.extend((3..k).map(|p| (p, 0)));
    want.push((k, 63));
    assert_eq!(fx.level0, want, "{name}: fixture: (key page, own pages)");
    let ki = &fx.read().keys[big(inline)];
    assert_eq!(
        (ki.page, ki.base, ki.head, ki.covered, ki.run_pages),
        (k, 2, 904, 64, 63),
        "{name}: fixture: the big group's (page, base, head, covered, own pages)"
    );
    assert_eq!(
        fx.span(big(inline), big(inline)),
        (2, k + 64 - 2),
        "{name}: fixture: the big group's span from its carried page passes 64 pages"
    );
    fx
}

fn fx_a() -> Fx {
    fx_big(15, 16)
}

fn fx_b() -> Fx {
    fx_big(3, 4)
}

/// Fixture A's entries under `Runs` (the charge baseline).
fn fx_a_runs() -> Fx {
    Fx::build(
        "fixture A (runs)",
        &big_ins(15),
        base_opts(ValueLayout::Runs),
        false,
    )
}

// ───────────────────────────── expected reads (the ruling) ─────────────────────────────

/// The reads one span load makes, in any order.
type Step = Vec<(u32, u32)>;

/// The step of a span of groups `lo..=hi`: one read from `lo`'s carried
/// page, or, when that passes [`CAP`] only through the carried page, the
/// groups from `lo`'s key page and the carried page read apart.
fn step_of(fx: &Fx, lo: usize, hi: usize) -> Step {
    let (start, len) = fx.span(lo, hi);
    let key = fx.page_of(lo);
    if len > CAP && start < key {
        vec![(key, start + len - key), (start, 1)]
    } else {
        vec![(start, len)]
    }
}

/// A forward scan from group `from` to the end: slice 041's reads (the
/// first one group, each next twice as many when `adaptive`, else as many
/// as fit), a group joining a read only while the span from the read's
/// first carried page stays within [`CAP`] pages.
fn fwd_steps(fx: &Fx, from: usize, adaptive: bool) -> Vec<Step> {
    let n = fx.level0.len();
    let first = if adaptive { 1 } else { usize::MAX };
    let (mut o, mut size, mut out) = (from, first, Vec::new());
    while o < n {
        let mut e = o + 1;
        while e < n && e - o < size && fx.span(o, e).1 <= CAP {
            e += 1;
        }
        out.push(step_of(fx, o, e - 1));
        o = e;
        size = if adaptive {
            size.saturating_mul(2)
        } else {
            usize::MAX
        };
    }
    out
}

/// A reverse scan from group `from` down (slice 048b R4: each read one
/// ascending block that ends at the group needed), sized as forward; a
/// lower group joins only while the span from its carried page stays
/// within [`CAP`] pages.
fn rev_steps(fx: &Fx, from: usize, adaptive: bool) -> Vec<Step> {
    let first = if adaptive { 1 } else { usize::MAX };
    let (mut o, mut size, mut out) = (from, first, Vec::new());
    loop {
        let mut s = o;
        while s > 0 && o + 1 - s < size && fx.span(s - 1, o).1 <= CAP {
            s -= 1;
        }
        out.push(step_of(fx, s, o));
        if s == 0 {
            break;
        }
        o = s - 1;
        size = if adaptive {
            size.saturating_mul(2)
        } else {
            usize::MAX
        };
    }
    out
}

/// No read passes [`CAP`] pages.
#[track_caller]
fn assert_cap(reads: &Reads, what: &str) {
    for &(s, n) in reads {
        assert!(
            n <= CAP,
            "{what}: a read of {n} pages from page {s} passes the 64-page span cap (the \
             carried page counts toward it); all reads {reads:?}"
        );
    }
}

/// `reads` are `steps` in order, each step's reads in any order.
#[track_caller]
fn assert_steps(reads: &Reads, steps: &[Step], what: &str) {
    let mut at = 0;
    for (i, st) in steps.iter().enumerate() {
        let mut got: Vec<(u32, u32)> = reads
            .get(at..at + st.len())
            .map(<[_]>::to_vec)
            .unwrap_or_default();
        let mut want = st.clone();
        got.sort_unstable();
        want.sort_unstable();
        assert!(
            got == want,
            "{what}: read step {i}: want {st:?} (any order), got {got:?}; all reads {reads:?}, \
             all steps {steps:?}"
        );
        at += st.len();
    }
    assert_eq!(
        at,
        reads.len(),
        "{what}: reads past the steps: {reads:?}, steps {steps:?}"
    );
}

/// The carried pages read apart that `steps` imply.
fn apart_in(steps: &[Step]) -> u64 {
    steps.iter().filter(|s| s.len() == 2).count() as u64
}

// ───────────────────────────── finding 1: the span cap ─────────────────────────────

/// Walks a `Table2` iterator to its end (`reverse`: by `prev`), each entry
/// against the model; the entries seen.
#[track_caller]
fn walk_table(
    it: &mut gluon_storage::table2::Table2Iter<'_, PageCache>,
    model: &Model,
    reverse: bool,
    what: &str,
) -> usize {
    let mut n = 0;
    loop {
        let step = if reverse { it.prev() } else { it.next() };
        match step.unwrap_or_else(|e| panic!("{what}: step {n}: {e}")) {
            Some(e) => {
                assert_eq!(
                    model.get(e.key).map(Vec::as_slice),
                    Some(e.value),
                    "{what}: entry {} lent a wrong value",
                    show(e.key)
                );
                n += 1;
            }
            None => return n,
        }
    }
}

/// Fixture A through a direct `Table2` iterator: a seek to K16's first
/// key reads K16 from its key page (64 pages) and its carried page 2
/// apart, counted. Today: one read `[(2, 80)]`.
#[test]
fn table_iter_seek_reads_the_carried_page_apart() {
    let what = "fixture A, Table2::iter seek into K16";
    let fx = fx_a();
    let log = LogFs::over(verify_util::arc(&fx.fs));
    let tab = Table2::open(&log.arc(), &fx.t.path, fx.t.pages(), fx.t.identity())
        .unwrap_or_else(|e| panic!("{what}: open: {e}"));
    log.clear();
    let c0 = apart();
    let mut it = tab.iter();
    it.seek(&gkey(16, 0))
        .unwrap_or_else(|e| panic!("{what}: seek: {e}"));
    let n = walk_table(&mut it, &fx.model, false, what);
    let counted = apart() - c0;
    assert_eq!(n, 16, "{what}: K16's 16 entries");
    let reads = fx.group_reads(&log.take());
    assert_cap(&reads, what);
    assert_steps(&reads, &[vec![(18, 64), (2, 1)]], what);
    assert_eq!(counted, 1, "{what}: the carried page read apart is counted");
}

/// Fixture A through a direct `Table2` iterator (not adaptive: each read
/// as many whole groups as fit): a full forward scan reads `[0, 18)`, then
/// K16 from its key page and page 2 apart; a full reverse scan reads K16
/// so first (the lowest group's carried page counts as well), then
/// `[0, 18)`. Every read within 64 pages, one carried page counted each.
#[test]
fn table_iter_full_scans_cap_every_read() {
    let fx = fx_a();
    let log = LogFs::over(verify_util::arc(&fx.fs));
    let tab = Table2::open(&log.arc(), &fx.t.path, fx.t.pages(), fx.t.identity())
        .unwrap_or_else(|e| panic!("fixture A: open: {e}"));
    let n_groups = fx.level0.len();
    for reverse in [false, true] {
        let what = if reverse {
            "fixture A, Table2::iter full reverse scan"
        } else {
            "fixture A, Table2::iter full forward scan"
        };
        let steps = if reverse {
            rev_steps(&fx, n_groups - 1, false)
        } else {
            fwd_steps(&fx, 0, false)
        };
        let want_steps: Vec<Step> = if reverse {
            vec![vec![(18, 64), (2, 1)], vec![(0, 18)]]
        } else {
            vec![vec![(0, 18)], vec![(18, 64), (2, 1)]]
        };
        assert_eq!(steps, want_steps, "{what}: test bug: the expected steps");
        log.clear();
        let c0 = apart();
        let mut it = tab.iter();
        if reverse {
            it.seek_to_last()
                .unwrap_or_else(|e| panic!("{what}: seek_to_last: {e}"));
        }
        let n = walk_table(&mut it, &fx.model, reverse, what);
        let counted = apart() - c0;
        assert_eq!(n, fx.model.len(), "{what}: every entry");
        let reads = fx.group_reads(&log.take());
        assert_cap(&reads, what);
        assert_steps(&reads, &steps, what);
        assert_eq!(
            counted,
            apart_in(&steps),
            "{what}: the carried page read apart is counted"
        );
    }
}

/// One uncached `Db` scan of `fx`: `seek` (`None`: the first key, or the
/// last in reverse) to the end; checked against the model, its reads
/// against `steps` and the carried pages counted.
#[track_caller]
fn db_scan(fx: &Fx, seek: Option<&[u8]>, reverse: bool, steps: &[Step], what: &str) {
    let (db, log) = fx.open(|o| o.block_cache_bytes = 0);
    let c0 = apart();
    let (got, want) = if reverse {
        (scan_rev(&db, seek), model_back(&fx.model, seek))
    } else {
        (scan_fwd(&db, seek), model_from(&fx.model, seek))
    };
    let got = got.unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    let counted = apart() - c0;
    assert!(
        got == want,
        "{what}: the scan returns the model ({} pairs, want {})",
        got.len(),
        want.len()
    );
    let reads = fx.group_reads(&log.take());
    assert_cap(&reads, what);
    assert_steps(&reads, steps, what);
    assert_eq!(
        counted,
        apart_in(steps),
        "{what}: each carried page read apart is counted"
    );
}

/// Fixtures A and B through an uncached `Db` (adaptive reads): a seek
/// into the big group, a full forward scan and a full reverse scan. Each
/// read within 64 pages; the big group read from its key page with its
/// carried page 2 apart, counted. Fixture B's seek reads `[(2, 68)]`
/// today.
#[test]
fn db_uncached_scans_cap_every_read() {
    for (fx, inline) in [(fx_b(), 3usize), (fx_a(), 15)] {
        let g = big(inline);
        let k = fx.page_of(g);
        let seek_steps = vec![vec![(k, 64), (2, 1)]];
        assert_eq!(
            fwd_steps(&fx, g, true),
            seek_steps,
            "{}: test bug: the seek's steps",
            fx.name
        );
        db_scan(
            &fx,
            Some(&gkey(g, 0)),
            false,
            &seek_steps,
            &format!("{}: uncached seek into the big group", fx.name),
        );
        let steps = fwd_steps(&fx, 0, true);
        db_scan(
            &fx,
            None,
            false,
            &steps,
            &format!("{}: uncached full forward scan", fx.name),
        );
        let steps = rev_steps(&fx, g, true);
        assert_eq!(
            steps.first(),
            Some(&vec![(k, 64), (2, 1)]),
            "{}: test bug: the reverse scan's first step",
            fx.name
        );
        db_scan(
            &fx,
            None,
            true,
            &steps,
            &format!("{}: uncached full reverse scan", fx.name),
        );
    }
}

/// The metadata charge of an uncached `DbIter` over `fx` right after
/// `pos` positioned it (048a P3's reading, as `tests/ilv_scan_reads.rs`).
fn charge_uncached(fx: &Fx, key: &[u8], pos: impl FnOnce(&mut DbIter<'_>)) -> u64 {
    let (db, _log) = fx.open(|o| o.block_cache_bytes = 0);
    let before = db.memory_usage().metadata.live;
    let mut it = db
        .iter(IterOptions::default())
        .unwrap_or_else(|e| panic!("{}: iter: {e}", fx.name));
    pos(&mut it);
    assert_eq!(
        it.key(),
        Some(key),
        "{}: positioned on {}",
        fx.name,
        show(key)
    );
    assert_eq!(
        it.value(),
        fx.model.get(key).map(Vec::as_slice),
        "{}: the value of {}",
        fx.name,
        show(key)
    );
    let after = db.memory_usage().metadata.live;
    drop(it);
    after.saturating_sub(before)
}

/// §I.4.3: fixture A's uncached user iterator, positioned in K16 (a
/// forward seek and a reverse `seek_for_prev`), holds at most what a runs
/// iterator holds on the same entries plus the per-iterator ILV items
/// (5,192 B). Today its span is 80 pages.
#[test]
fn uncached_iterator_charge_within_runs_plus_items() {
    let ilv = fx_a();
    let runs = fx_a_runs();
    let (first, last) = (gkey(16, 0), gkey(16, 15));
    let fwd = |it: &mut DbIter<'_>| it.seek(&first).expect("seek");
    let rev = |it: &mut DbIter<'_>| it.seek_for_prev(&last).expect("seek_for_prev");
    for (dir, key, ilv_c, runs_c) in [
        (
            "forward seek",
            &first,
            charge_uncached(&ilv, &first, fwd),
            charge_uncached(&runs, &first, fwd),
        ),
        (
            "reverse seek",
            &last,
            charge_uncached(&ilv, &last, rev),
            charge_uncached(&runs, &last, rev),
        ),
    ] {
        assert!(
            ilv_c <= runs_c + ITEMS,
            "fixture A, uncached {dir} to {}: an ILV iterator holds {ilv_c} B, a runs one \
             {runs_c} B: more than §I.4.3's per-iterator items ({ITEMS} B) apart (a span past \
             64 pages?)",
            show(key)
        );
    }
}

// ───────────────────────────── finding 2: the reverse memo ─────────────────────────────

#[test]
fn reverse_uncached_scan_hashes_once_per_buffer() {
    ilv_path_util::named::uncached_rehash_rev();
}

// ───────────────────────────── finding 3: I8 through a cache ─────────────────────────────

/// `named::disagreement`'s store: the boundary fixture with K2's
/// `rhash[0]` (page 2) changed and K2 resealed.
fn disagreeing_store() -> (SimFs, Model) {
    let (fs, model) = boundary_store();
    edit_table(&fs, |pages, seed| {
        let b = &mut pages[4];
        let at = usize::from(u16::from_le_bytes([b[0x2E], b[0x2F]]));
        b[at] ^= 0x01;
        reseal(b, seed);
    });
    (fs, model)
}

/// One cached table scan to the end or the first error; every entry lent
/// checked against the model.
fn cached_scan(
    tab: &Table2,
    cache: &mut PageCache,
    model: &Model,
    reverse: bool,
    what: &str,
) -> gluon_storage::Result<usize> {
    let mut it = tab.iter_cached(cache);
    if reverse {
        it.seek_to_last()?;
    }
    let mut n = 0;
    loop {
        let step = if reverse { it.prev() } else { it.next() };
        match step? {
            Some(e) => {
                assert_eq!(
                    model.get(e.key).map(Vec::as_slice),
                    Some(e.value),
                    "{what}: entry {} lent a wrong value",
                    show(e.key)
                );
                n += 1;
            }
            None => return Ok(n),
        }
    }
}

/// I8 (§I.3.2) through a cache: the disagreement fixture scanned twice
/// through one `PageCache` (`Table2::iter_cached`), forward, then with a
/// fresh cache in reverse. The first scan reads and admits the pages; the
/// second finds K2's key page and page 2 cached, and its memo of page 2
/// (from K0, or K4 in reverse) holds another hash than K2's `rhash[0]`:
/// both scans are `Corruption`.
#[test]
fn cached_gather_finds_i8_on_every_scan() {
    let (fs, model) = disagreeing_store();
    let t = verify_util::sim_tables(&fs).remove(0);
    let tab = Table2::open(&verify_util::arc(&fs), &t.path, t.pages(), t.identity())
        .unwrap_or_else(|e| panic!("I8 cached: open the table: {e}"));
    for reverse in [false, true] {
        let dir = if reverse { "reverse" } else { "forward" };
        let mut cache = PageCache::new();
        for scan in 1..=2 {
            let what = format!("I8 cached, {dir} scan {scan} through one shared PageCache");
            let r = cached_scan(&tab, &mut cache, &model, reverse, &what);
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "{what}: K2 disagrees with the memo on page 2's hash: the scan must be \
                 Corruption, got {r:?} ({} pages cached)",
                cache.len()
            );
        }
    }
}

// ───────────────────────────── finding 4: a shell boundary ─────────────────────────────

/// What a [`FlipFs`] does: once armed, every read of table `table` that
/// covers byte `at` of page `page` after the first such read has that
/// byte flipped.
#[derive(Debug, Default)]
struct FlipState {
    table: u64,
    page: u32,
    at: usize,
    armed: bool,
    seen: u32,
    flipped: u32,
}

/// A wrapper `Fs` that plants a flipped byte in every read of one page
/// after the first (a fault on re-reads only).
#[derive(Debug, Clone)]
struct FlipFs {
    inner: Arc<dyn Fs>,
    st: Arc<Mutex<FlipState>>,
}

impl FlipFs {
    fn arm(&self) {
        let mut s = self.st.lock().unwrap();
        s.armed = true;
        s.seen = 0;
        s.flipped = 0;
    }

    fn flipped(&self) -> u32 {
        self.st.lock().unwrap().flipped
    }
}

#[derive(Debug)]
struct FlipReader {
    inner: Arc<dyn ReadableFile>,
    table: Option<u64>,
    st: Arc<Mutex<FlipState>>,
}

impl FlipReader {
    fn after(&self, offset: u64, buf: &mut [u8]) {
        let Some(t) = self.table else {
            return;
        };
        let mut s = self.st.lock().unwrap();
        if !s.armed || t != s.table {
            return;
        }
        let x = u64::from(s.page) * PAGE as u64 + s.at as u64;
        if x < offset || x >= offset + buf.len() as u64 {
            return;
        }
        s.seen += 1;
        if s.seen >= 2 {
            buf[(x - offset) as usize] ^= 0x5A;
            s.flipped += 1;
        }
    }
}

impl ReadableFile for FlipReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact_at(offset, buf)?;
        self.after(offset, buf);
        Ok(())
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let mut b = self.inner.read_block(offset, len, spare)?;
        self.after(offset, &mut b);
        Ok(b)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

/// A table path's number (`{number:016x}.gtb`).
fn number_of(p: &Path) -> Option<u64> {
    if p.extension().is_none_or(|e| e != "gtb") {
        return None;
    }
    u64::from_str_radix(p.file_stem()?.to_str()?, 16).ok()
}

impl Fs for FlipFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(FlipReader {
            inner: self.inner.open(path)?,
            table: number_of(path),
            st: Arc::clone(&self.st),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

/// The ordinals at which index level 0's pages after the first start
/// (index pages with level byte 0, in order; `n` at `0x04`).
fn level0_starts(t: &verify_util::TableInfo) -> Vec<usize> {
    let (mut cum, mut out) = (0usize, Vec::new());
    for p in t.index_pages() {
        let pg = t.page(p);
        if pg[0x09] != 0 {
            continue;
        }
        if cum > 0 {
            out.push(cum);
        }
        cum += usize::from(u16::from_le_bytes([pg[0x04], pg[0x05]]));
    }
    assert_eq!(
        cum, t.footer.key_pages as usize,
        "fixture: index level 0's entries are the key pages"
    );
    out
}

/// Groups of the shell-boundary fixture: `n` groups of one 5,000 B value,
/// except: group `b - 1` sized so the stream's partial page `c` (its last
/// own page) is filled to 904; A = `b` a 600 B value wholly in `c`; B =
/// `b + 1` a 5,000 B value from `c` at 1,504 into one own page; then three
/// groups of inline values.
fn shell_spec(n: usize, b: usize) -> Vec<Vec<(usize, usize)>> {
    let mut spec = vec![vec![(0usize, 5000usize)]; n];
    let fill = (5000 * (b - 1)) % PAGE;
    let l = 5000 + (904 + 2 * PAGE - (fill + 5000) % PAGE) % PAGE;
    spec[b - 1] = vec![(0, l)];
    spec[b] = vec![(0, 600)];
    spec[b + 1] = vec![(0, 5000)];
    for s in &mut spec[b + 2..b + 5] {
        s.clear();
    }
    spec
}

/// The shell-boundary fixture (`max_back` 4, compacted to one bottom
/// table so it can be held as a shell), and A's ordinal: the first entry
/// of index level 0's second page. Built until the boundary lands on the
/// group shaped for it.
fn fx_shell_boundary() -> (Fx, usize) {
    let n = 600;
    let mut b = 300;
    for _ in 0..4 {
        let fx = Fx::build(
            "fx_shell_boundary",
            &groups(&shell_spec(n, b), 0x1158_0004),
            base_opts(ilv(4)),
            true,
        );
        let starts = level0_starts(&fx.t);
        let first = *starts
            .first()
            .expect("fx_shell_boundary: fixture: index level 0 has several pages");
        assert!(
            (2..n - 6).contains(&first),
            "fx_shell_boundary: fixture: level 0's second page starts at {first}"
        );
        if first != b {
            b = first;
            continue;
        }
        let (pa, ra) = fx.level0[b - 1];
        let c = pa + ra;
        assert!(
            ra > 0,
            "fx_shell_boundary: fixture: group b-1 has own pages"
        );
        assert_eq!(
            (fx.level0[b], fx.level0[b + 1]),
            ((c + 1, 0), (c + 2, 1)),
            "fx_shell_boundary: fixture: A (b = {b}) has no own page, B one"
        );
        assert_eq!(
            fx.value_pages_of(&gkey(b, 0)),
            vec![c],
            "fx_shell_boundary: fixture: A's value lies wholly in c = {c}"
        );
        assert_eq!(
            fx.value_pages_of(&gkey(b + 1, 0)),
            vec![c, c + 3],
            "fx_shell_boundary: fixture: B's value continues c into its own page"
        );
        let r = fx.read();
        let (ka, kb) = (&r.keys[b], &r.keys[b + 1]);
        assert_eq!(
            (ka.base, ka.head, ka.covered, kb.base, kb.head, kb.covered),
            (c, 904, 1, c, 1504, 2),
            "fx_shell_boundary: fixture: A's and B's ranges"
        );
        return (fx, b);
    }
    panic!("fx_shell_boundary: fixture: the level 0 boundary did not settle");
}

/// What stepping through A and B did.
struct Window {
    /// `Err` when a step failed (the stepping stopped there).
    result: gluon_storage::Result<()>,
    reads: Reads,
    hashes: u64,
    apart: u64,
    flipped: u32,
}

/// The shell (no block cache) over a [`FlipFs`] (armed when `flip`):
/// seek to group `b - 1`, step to its last entry, then step through A
/// and B's 32 entries, each value checked against the model (a wrong
/// value panics); the group-region reads, value-page hashes and carried
/// pages read apart of that window.
fn shell_window(fx: &Fx, b: usize, c: u32, flip: bool) -> Window {
    let ff = FlipFs {
        inner: verify_util::arc(&fx.fs),
        st: Arc::new(Mutex::new(FlipState {
            table: fx.number(),
            page: c,
            at: 2000,
            ..FlipState::default()
        })),
    };
    let log = LogFs::over(Arc::new(ff.clone()));
    let mut o = fx.opts.clone();
    o.metadata_limit = Some(1);
    o.block_cache_bytes = 0;
    let db = Db::open(log.arc(), verify_util::dir(), o)
        .unwrap_or_else(|e| panic!("fx_shell_boundary: open: {e}"));
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("fx_shell_boundary: load the table: {e}"));
    let st = db.table_cache_stats();
    assert!(
        st.shells == 1 && st.full == 0,
        "fx_shell_boundary: fixture: the table is held as a shell: {st:?}"
    );
    let mut it = db
        .iter(IterOptions::default())
        .unwrap_or_else(|e| panic!("fx_shell_boundary: iter: {e}"));
    it.seek(&gkey(b - 1, 0))
        .unwrap_or_else(|e| panic!("fx_shell_boundary: seek: {e}"));
    for i in 0..16 {
        if i > 0 {
            it.next()
                .unwrap_or_else(|e| panic!("fx_shell_boundary: step to b-1 e{i:02}: {e}"));
        }
        assert_eq!(it.key(), Some(gkey(b - 1, i).as_slice()));
    }
    log.clear();
    if flip {
        ff.arm();
    }
    let (h0, c0) = (hashes(), apart());
    let mut result = Ok(());
    'walk: for g in [b, b + 1] {
        for i in 0..16 {
            if let Err(e) = it.next() {
                result = Err(e);
                break 'walk;
            }
            let key = gkey(g, i);
            assert_eq!(
                it.key(),
                Some(key.as_slice()),
                "fx_shell_boundary (flip {flip}): the step onto {}",
                show(&key)
            );
            assert!(
                it.value() == fx.model.get(&key).map(Vec::as_slice),
                "fx_shell_boundary (flip {flip}): {} lent a wrong value (every byte lent from \
                 B's key slot must have hashed equal to its rhash[0])",
                show(&key)
            );
        }
    }
    Window {
        result,
        reads: fx.group_reads(&log.take()),
        hashes: hashes() - h0,
        apart: apart() - c0,
        flipped: ff.flipped(),
    }
}

/// Finding 4 (§I.3.2, L1, L2): see the module doc.
#[test]
fn shell_boundary_carried_page_read_once() {
    let (fx, b) = fx_shell_boundary();
    let c = fx.level0[b - 1].0 + fx.level0[b - 1].1;
    // A planted fault on every read of c after the first: whatever is
    // read again, no wrong byte is lent (asserted in the walk).
    // A re-read that is hashed fails (`Corruption`); one that is never
    // read leaves the walk `Ok`.
    let w = shell_window(&fx, b, c, true);
    if w.flipped == 0 {
        w.result.as_ref().unwrap_or_else(|e| {
            panic!("fx_shell_boundary (flip armed, nothing flipped): stepping through A and B: {e}")
        });
    }
    let w = shell_window(&fx, b, c, false);
    w.result
        .as_ref()
        .unwrap_or_else(|e| panic!("fx_shell_boundary: stepping through A and B: {e}"));
    let reads_c = w
        .reads
        .iter()
        .filter(|&&(s, n)| (s..s + n).contains(&c))
        .count() as u64;
    assert_eq!(
        reads_c, 1,
        "fx_shell_boundary: c = {c} is read from the file once across A (b = {b}) and B (reads \
         {:?}; {} counted apart)",
        w.reads, w.apart
    );
    assert_eq!(
        w.apart, 1,
        "fx_shell_boundary: one carried page read apart, counted (reads {:?})",
        w.reads
    );
    assert!(
        (reads_c + 1..=3).contains(&w.hashes),
        "fx_shell_boundary: {} value-page hashes across A and B: want at least the reads of c \
         ({reads_c}) plus B's own page, at most 3 (c for A, c again in a new buffer, B's own \
         page); reads {:?}",
        w.hashes,
        w.reads
    );
}
