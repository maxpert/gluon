//! Slice 059 §3 tests 3 and 4 (`the design notes`).
//!
//! - **Test 3:** one flip per region, each detected with the right kind and
//!   file (`verify_util::named`; the region names the format lacks are
//!   mapped in `verify_util`'s module docs); a WAL record before the synced
//!   end; a manifest-named table missing or truncated; many flips in many
//!   tables, every one reported; `problems_total` past the 1,000 cap.
//! - **Test 4:** semantic edits with valid checksums: a key page resealed
//!   after a structural edit (`Structure`), two key pages swapped and
//!   resealed (`Structure` or `Order`), and a footer that is not its
//!   manifest record's (`Bounds`).
//! - **Slice RPR-1:** a forged manifest whose bounds or entry count are not
//!   the table's, or that puts an L0 table in L1 between two tables whose
//!   keys it overlaps, is refused at open. No forged record can reach
//!   verify's `LevelOverlap` any more.
//!
//! Open refuses a manifest whose L1+ bounds overlap (`check_version`), and
//! refuses a missing or short table (it reads every table's tail), so the
//! missing and truncated tables go after open, as does the footer.

mod audit_util;
mod verify_util;

use gluon_storage::Db;
use gluon_storage::page::PAGE_SIZE;
use gluon_storage::verify::{MAX_PROBLEMS, ProblemKind};
use gluon_storage::{Options, WriteBatch};

use verify_util::named::{self, REGIONS};
use verify_util::{
    arc, dir, fill, fresh, install_manifest, key_page_near, of, open_rw, opts, reseal, rewrite,
    show, sim_tables, state, table_where, verify,
};

// ───────────────────────────── test 3 ─────────────────────────────

#[test]
fn flip_in_a_key_page() {
    named::key_page_flip();
}

#[test]
fn flip_in_a_run_page() {
    named::run_page_flip();
}

#[test]
fn flip_in_a_value_page() {
    named::value_page_flip();
}

#[test]
fn flip_in_the_index_run() {
    named::index_flip();
}

#[test]
fn flip_in_the_fence() {
    named::fence_flip();
}

#[test]
fn flip_in_the_filter_run() {
    named::filter_flip();
}

#[test]
fn flip_in_the_range_delete_section() {
    named::range_del_flip();
}

#[test]
fn flip_in_the_footer() {
    named::footer_flip();
}

#[test]
fn flip_in_a_trailer() {
    named::trailer_flip();
}

#[test]
fn flip_in_a_wal_record_before_the_synced_end() {
    named::wal_flip();
}

#[test]
fn missing_table() {
    named::missing_table();
}

#[test]
fn truncated_table() {
    named::truncated_table();
}

#[test]
fn every_table_flip_is_reported() {
    named::every_table_flip_reported();
}

/// Every region at once, each in its own table where it can be: every one
/// is reported (the checker keeps going across regions and tables).
#[test]
fn every_region_at_once() {
    let fs = fresh();
    let db = open_rw(&fs);
    let ts = sim_tables(&fs);
    let mut rots = Vec::new();
    for region in REGIONS {
        let (t, range) = named::locate(&ts, region);
        let rot = verify_util::rot_in(&fs, &t.path, range.clone());
        rots.push((region, t.name.clone(), range, rot));
    }
    let r = verify(&db);
    for (region, name, range, rot) in &rots {
        assert!(
            of(&r, name).iter().any(|p| p.kind == ProblemKind::Checksum),
            "{region:?} {rot:?} ({range:?} of {name}) not reported; {}",
            show(&r)
        );
    }
}

/// A store whose tables hold more than 1,000 key pages: 3,000 entries of
/// 1,500-byte inline values (two a page), in two L0 tables.
fn many_pages_store() -> (gluon_storage::fs::SimFs, Options) {
    let fs = gluon_storage::fs::SimFs::new();
    let mut o = opts();
    o.inline_value_max = 2_048;
    o.memtable_bytes = 16 << 20;
    let db = Db::open(arc(&fs), dir(), o.clone()).expect("test: open");
    for half in 0..2u64 {
        let mut b = WriteBatch::new();
        for i in half * 1_500..(half + 1) * 1_500 {
            b.put(format!("m{i:015}").as_bytes(), &fill(i, 1_500));
            if b.len() >= 100 {
                db.write(&b, false).expect("test: write");
                b = WriteBatch::new();
            }
        }
        if !b.is_empty() {
            db.write(&b, false).expect("test: write");
        }
        db.flush().expect("test: flush");
    }
    db.close().expect("test: close");
    (fs, o)
}

/// Test 3: one flipped byte in every key page of every table (more than
/// 1,000): `problems` holds exactly 1,000, `problems_total` counts every
/// one.
#[test]
fn problems_total_counts_past_the_cap() {
    let (fs, o) = many_pages_store();
    let ts = sim_tables(&fs);
    let key_pages: u64 = ts.iter().map(|t| u64::from(t.footer.key_pages)).sum();
    assert!(
        key_pages > MAX_PROBLEMS as u64 + 100,
        "test bug: {key_pages} key pages in {} tables",
        ts.len()
    );
    for t in &ts {
        let mut b = t.bytes.clone();
        for (p, _) in t.key_pages() {
            b[p as usize * PAGE_SIZE + 0x200] ^= 0x10;
        }
        rewrite(&fs, &t.path, &b);
    }
    let db = Db::open(arc(&fs), dir(), o).expect("open: no key page is read at open");
    let r = verify(&db);
    assert_eq!(MAX_PROBLEMS, 1_000);
    assert_eq!(
        r.problems.len(),
        MAX_PROBLEMS,
        "the list is capped; {}",
        show(&r)
    );
    assert!(
        r.problems_total >= key_pages,
        "{key_pages} flipped key pages, problems_total {}; {}",
        r.problems_total,
        show(&r)
    );
    assert!(
        r.problems.iter().all(|p| p.kind == ProblemKind::Checksum),
        "every flip is a checksum mismatch; {}",
        show(&r)
    );
}

// ───────────────────────────── test 4 ─────────────────────────────

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

/// Offset of entry `i`'s `kend` in a key page (design 04 §1.3: group
/// `i / 16`, column `+0x50`).
fn kend_at(i: usize) -> usize {
    0x80 + 128 * (i / 16) + 0x50 + 2 * (i % 16)
}

/// Asserts that `name` has a problem, that each of its problems is one of
/// `allowed` (never `Checksum`: the checksums are valid), and that no
/// other file has one.
#[track_caller]
fn assert_semantic(
    r: &gluon_storage::verify::VerifyReport,
    name: &str,
    allowed: &[ProblemKind],
    what: &str,
) {
    let mine = of(r, name);
    assert!(
        !mine.is_empty(),
        "{what}: nothing reported for {name}; {}",
        show(r)
    );
    assert!(
        mine.iter().all(|p| allowed.contains(&p.kind)),
        "{what}: kinds for {name} must be among {allowed:?}; {}",
        show(r)
    );
    assert!(
        r.problems.iter().all(|p| p.file.ends_with(name)),
        "{what}: problems for other files; {}",
        show(r)
    );
}

/// Test 4: a key page whose last `kend` points one past its key heap,
/// resealed: `Structure`, never `Checksum`.
#[test]
fn resealed_structural_edit_is_structure() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    let p = key_page_near(&t, 0.5);
    let mut b = t.bytes.clone();
    let pg = &mut b[p as usize * PAGE_SIZE..(p as usize + 1) * PAGE_SIZE];
    let n = usize::from(le16(pg, 0x04));
    let kheap_len = le16(pg, 0x10);
    let at = kend_at(n - 1);
    pg[at..at + 2].copy_from_slice(&(kheap_len + 1).to_le_bytes());
    reseal(pg, t.identity().seed());
    rewrite(&fs, &t.path, &b);
    let db = open_rw(&fs);
    let r = verify(&db);
    let what = format!("key page {p} of {}: kend past the heap, resealed", t.name);
    assert_semantic(
        &r,
        &t.name,
        &[ProblemKind::Structure, ProblemKind::Order],
        &what,
    );
    assert!(
        of(&r, &t.name)
            .iter()
            .any(|x| x.kind == ProblemKind::Structure),
        "{what}: no Structure; {}",
        show(&r)
    );
}

/// Test 4: two adjacent key pages (no run pages) swapped, each with its own
/// `page_no` and checksum: keys out of order across pages, and pages that
/// disagree with index level 0. `Order` or `Structure`, never `Checksum`.
#[test]
fn swapped_key_pages_are_order_or_structure() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    let kp = t.key_pages();
    let mid = kp.len() / 2;
    let i = (1..kp.len() - 2)
        .map(|d| (mid + d) % (kp.len() - 2) + 1)
        .find(|&i| kp[i].1 == 0 && kp[i + 1].1 == 0 && kp[i + 1].0 == kp[i].0 + 1)
        .expect("test bug: no two adjacent key pages without runs");
    let (p, q) = (kp[i].0 as usize, kp[i + 1].0 as usize);
    let mut b = t.bytes.clone();
    let (pa, pb) = (
        b[p * PAGE_SIZE..(p + 1) * PAGE_SIZE].to_vec(),
        b[q * PAGE_SIZE..(q + 1) * PAGE_SIZE].to_vec(),
    );
    b[p * PAGE_SIZE..(p + 1) * PAGE_SIZE].copy_from_slice(&pb);
    b[q * PAGE_SIZE..(q + 1) * PAGE_SIZE].copy_from_slice(&pa);
    let seed = t.identity().seed();
    for no in [p, q] {
        let pg = &mut b[no * PAGE_SIZE..(no + 1) * PAGE_SIZE];
        pg[0xFF0..0xFF4].copy_from_slice(&(no as u32).to_le_bytes());
        reseal(pg, seed);
    }
    rewrite(&fs, &t.path, &b);
    let db = open_rw(&fs);
    let r = verify(&db);
    assert_semantic(
        &r,
        &t.name,
        &[ProblemKind::Order, ProblemKind::Structure],
        &format!("key pages {p} and {q} of {} swapped, resealed", t.name),
    );
}

/// The position of the first table of L1+ recorded without range
/// tombstones (tag 7), whose bounds the load does not compare.
fn plain_deep(st: &gluon_storage::manifest::VersionState) -> (usize, usize) {
    st.levels
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(l, ts)| ts.iter().position(|m| m.rd.is_none()).map(|i| (l, i)))
        .expect("test bug: no L1+ table without range tombstones")
}

/// Slice RPR-1: the load compares a table's record with its footer, so a
/// store with a forged one does not open.
#[track_caller]
fn assert_refused(fs: &gluon_storage::fs::SimFs, what: &str) {
    let r = verify_util::open(fs, opts());
    assert!(
        matches!(r, Err(gluon_storage::Error::Corruption(_))),
        "{what}: {:?}",
        r.map(drop)
    );
}

/// Test 4: a table's footer, rewritten under the open store, has a higher
/// `max_seq` than the manifest records: `Bounds`, for that table only.
/// Before slice RPR-1 the manifest was forged, with one more entry.
#[test]
fn footer_max_seq_past_the_record_is_bounds() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+, no range deletes", |t| {
        t.level > 0 && t.footer.rd.is_none()
    });
    let db = open_rw(&fs);
    let mut b = t.bytes.clone();
    let at = b.len() - PAGE_SIZE;
    let footer = &mut b[at..];
    footer[0x90..0x98].copy_from_slice(&(t.footer.max_seq + 1).to_le_bytes());
    reseal(footer, t.identity().seed());
    rewrite(&fs, &t.path, &b);
    let r = verify(&db);
    assert_semantic(&r, &t.name, &[ProblemKind::Bounds], "footer max_seq + 1");
}

/// The manifest records one more entry than the table holds.
#[test]
fn manifest_entry_count_is_refused_at_open() {
    let fs = fresh();
    let a = arc(&fs);
    let mut st = state(&a, dir());
    let (l, i) = plain_deep(&st);
    st.levels[l][i].entries += 1;
    install_manifest(&a, dir(), st);
    assert_refused(&fs, "manifest entries + 1");
}

/// The manifest's smallest key is below the table's first key (still clear
/// of the table before it).
#[test]
fn manifest_smallest_is_refused_at_open() {
    let fs = fresh();
    let a = arc(&fs);
    let mut st = state(&a, dir());
    let (l, i) = plain_deep(&st);
    let lower = match i {
        0 => b"a".to_vec(),
        _ => {
            let mut k = st.levels[l][i - 1].largest.clone();
            k.push(0);
            k
        }
    };
    assert!(lower < st.levels[l][i].smallest, "test bug: not lower");
    st.levels[l][i].smallest = lower;
    install_manifest(&a, dir(), st);
    assert_refused(&fs, "manifest smallest lowered");
}

/// Test 4: a forged manifest moves the L0 table without range tombstones
/// (keys 4,000..4,400) into the deepest level, between two tables, under
/// manifest bounds that fit the gap; its real keys overlap a neighbour's.
/// Before slice RPR-1 it opened, and verify reported `LevelOverlap`.
#[test]
fn forged_level_overlap_is_refused_at_open() {
    let fs = fresh();
    let a = arc(&fs);
    let mut st = state(&a, dir());
    let deep = st
        .levels
        .iter()
        .rposition(|l| !l.is_empty())
        .filter(|&l| l >= 1)
        .expect("test bug: no L1+ table");
    let pos = st.levels[0]
        .iter()
        .position(|m| m.rd.is_none())
        .expect("test bug: no plain L0 table");
    let mut m = st.levels[0].remove(pos);
    let level = &mut st.levels[deep];
    let k = (level.len() / 2).saturating_sub(1);
    let mut lo = level[k].largest.clone();
    lo.push(0);
    let mut hi = lo.clone();
    hi.push(0);
    if let Some(next) = level.get(k + 1) {
        assert!(hi < next.smallest, "test bug: no gap");
    }
    m.smallest = lo;
    m.largest = hi;
    level.insert(k + 1, m);
    install_manifest(&a, dir(), st);
    assert_refused(&fs, &format!("an L0 table moved into L{deep}"));
}
