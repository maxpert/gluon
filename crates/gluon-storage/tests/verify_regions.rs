//! Damage in each region of a store, and what `verify` reports for it.
//!
//! - **Flips:** one flip per region, each detected with the right kind and
//!   file (`verify_util::named`; the region names the format lacks are
//!   mapped in `verify_util`'s module docs); a WAL record before the synced
//!   end; a manifest-named table missing or truncated; many flips in many
//!   tables, every one reported; `problems_total` past the 1,000 cap.
//! - **Semantic edits** with valid checksums: a frame resealed
//!   after a structural edit (`Structure`), two frames swapped and
//!   resealed (`Structure` or `Order`), and a footer that is not its
//!   manifest record's (`Bounds`).
//! - **Random edits** with valid checksums, in every part of a table: `verify`
//!   never panics and never fails.
//! - **Forged manifests:** one whose bounds or entry count are not the
//!   table's, or that puts an L0 table in L1 between two tables whose keys it
//!   overlaps, is refused at open. No forged record can reach verify's
//!   `LevelOverlap`.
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
    arc, dir, fill, fresh, install_manifest, of, open_rw, opts, reseal, reseal_frame, rewrite,
    show, sim_tables, state, table_where, verify,
};

// ───────────────────────────── flips ─────────────────────────────

#[test]
fn flip_in_a_frame() {
    named::frame_flip();
}

#[test]
fn flip_in_a_value_page() {
    named::value_page_flip();
}

#[test]
fn flip_in_a_cut_value() {
    named::cut_value_flip();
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

/// A store whose tables hold more than 1,000 frames: 3,000 entries of
/// 1,500 bytes that do not pack (two a page), in two L0 tables.
fn many_pages_store() -> (gluon_storage::fs::SimFs, Options) {
    let fs = gluon_storage::fs::SimFs::new();
    let mut o = opts();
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

/// One flipped byte in every frame of every table (more than
/// 1,000): `problems` holds exactly 1,000, `problems_total` counts every
/// one.
#[test]
fn problems_total_counts_past_the_cap() {
    let (fs, o) = many_pages_store();
    let ts = sim_tables(&fs);
    let frames: u64 = ts.iter().map(|t| u64::from(t.footer.frames)).sum();
    assert!(
        frames > MAX_PROBLEMS as u64 + 100,
        "test bug: {frames} frames in {} tables",
        ts.len()
    );
    for t in &ts {
        let mut b = t.bytes.clone();
        for (p, _) in t.frame_list() {
            b[p as usize * PAGE_SIZE + 0x200] ^= 0x10;
        }
        rewrite(&fs, &t.path, &b);
    }
    let db = Db::open(arc(&fs), dir(), o).expect("open: no frame is read at open");
    let r = verify(&db);
    assert_eq!(MAX_PROBLEMS, 1_000);
    assert_eq!(
        r.problems.len(),
        MAX_PROBLEMS,
        "the list is capped; {}",
        show(&r)
    );
    assert!(
        r.problems_total >= frames,
        "{frames} flipped frames, problems_total {}; {}",
        r.problems_total,
        show(&r)
    );
    assert!(
        r.problems.iter().all(|p| p.kind == ProblemKind::Checksum),
        "every flip is a checksum mismatch; {}",
        show(&r)
    );
}

// ───────────────────────────── semantic edits ─────────────────────────────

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

/// A frame that says a wrong length of its key block, resealed: `Structure`, never
/// `Checksum`.
#[test]
fn resealed_structural_edit_is_structure() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    let frames = t.frames();
    let at = frames[frames.len() / 2].at;
    let mut b = t.bytes.clone();
    // The unpacked length of the key block.
    b[at + 10] ^= 1;
    reseal_frame(&mut b, at, t.identity().seed());
    rewrite(&fs, &t.path, &b);
    let db = open_rw(&fs);
    let r = verify(&db);
    let what = format!("frame at {at} of {}: a wrong length, resealed", t.name);
    assert_semantic(&r, &t.name, &[ProblemKind::Structure], &what);
}

/// Two frames of a page each swapped, each resealed for its new place: keys out of
/// order across frames, and frames that disagree with the index. `Order` or
/// `Structure`, never `Checksum`.
#[test]
fn swapped_frames_are_order_or_structure() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+ with two whole pages", |t| {
        t.level > 0 && t.whole_pages().len() >= 2
    });
    let whole = t.whole_pages();
    let mid = whole.len() / 2;
    let (p, q) = (whole[mid - 1] as usize, whole[mid] as usize);
    let mut b = t.bytes.clone();
    let (a, z) = (p * PAGE_SIZE, q * PAGE_SIZE);
    b[a..a + PAGE_SIZE].copy_from_slice(&t.bytes[z..z + PAGE_SIZE]);
    b[z..z + PAGE_SIZE].copy_from_slice(&t.bytes[a..a + PAGE_SIZE]);
    for at in [a, z] {
        reseal_frame(&mut b, at, t.identity().seed());
    }
    rewrite(&fs, &t.path, &b);
    let db = open_rw(&fs);
    let r = verify(&db);
    assert_semantic(
        &r,
        &t.name,
        &[ProblemKind::Order, ProblemKind::Structure],
        &format!(
            "the frames of pages {p} and {q} of {} swapped, resealed",
            t.name
        ),
    );
}

/// One random bit in each part of a table, sealed again: whatever it says now, `verify`
/// gives a report and neither fails nor panics.
#[test]
fn resealed_random_edits_never_panic() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let db = open_rw(&fs);
    let mut r = gluon_storage::fs::SimRng::new(0x5EA1ED);
    let t = table_where(&ts, "range deletes", |t| t.footer.rd.is_some());
    let seed = t.identity().seed();
    let frames: Vec<usize> = t.frames().iter().map(|f| f.at).collect();
    for round in 0..200 {
        let mut b = t.bytes.clone();
        let what = if round % 2 == 0 {
            // From its header to the end of its first page, half of them in the header
            // and the first bytes of the key block.
            let at = frames[r.below(frames.len() as u64) as usize];
            let len = PAGE_SIZE - at % PAGE_SIZE;
            let most = if round % 4 == 0 { len.min(64) } else { len };
            let i = at + 8 + r.below(most as u64 - 8) as usize;
            b[i] ^= 1 << r.below(8);
            reseal_frame(&mut b, at, seed);
            format!("round {round}: byte {i}, the frame at {at}")
        } else {
            let first = t.footer.frame_pages + t.footer.codec.dict_pages;
            let p = if round % 4 == 1 {
                t.footer_page()
            } else {
                first + r.below(u64::from(t.pages() - first)) as u32
            } as usize;
            let i = p * PAGE_SIZE + r.below(0xFF8) as usize;
            b[i] ^= 1 << r.below(8);
            reseal(&mut b[p * PAGE_SIZE..][..PAGE_SIZE], seed);
            format!("round {round}: byte {i}, page {p} of {}", t.pages())
        };
        rewrite(&fs, &t.path, &b);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| db.verify()));
        let r = r.unwrap_or_else(|_| panic!("{what}: verify panicked"));
        r.unwrap_or_else(|e| panic!("{what}: verify: {e}"));
    }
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

/// The load compares a table's record with its footer, so a store with a
/// forged one does not open.
#[track_caller]
fn assert_refused(fs: &gluon_storage::fs::SimFs, what: &str) {
    let r = verify_util::open(fs, opts());
    assert!(
        matches!(r, Err(gluon_storage::Error::Corruption(_))),
        "{what}: {:?}",
        r.map(drop)
    );
}

/// A table's footer, rewritten under the open store, has a higher `max_seq`
/// than the manifest records, and than its frames have: `Bounds` and `Structure`, for
/// that table only.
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
    // The footer is wrong against its own frames too.
    let kinds = [ProblemKind::Bounds, ProblemKind::Structure];
    assert_semantic(&r, &t.name, &kinds, "footer max_seq + 1");
    for kind in kinds {
        assert!(of(&r, &t.name).iter().any(|p| p.kind == kind), "{kind:?}");
    }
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

/// A forged manifest that moves the L0 table without range tombstones (keys
/// 4,000..4,400) into the deepest level, between two tables, under manifest
/// bounds that fit the gap, while its real keys overlap a neighbour's, is
/// refused at open.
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
