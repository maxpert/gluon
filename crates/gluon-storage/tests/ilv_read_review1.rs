//! Compaction inputs are checked for breaks in the value stream and for non-zero
//! padding, user reads are not, and `compact_all` reports a table it cannot load.
//! Two rules of `Db::verify` matter here. I6: a key page's range with `head > 0`
//! starts exactly where the range before it ended. I7: the bytes of a value page
//! after its last value are zero.
//!
//! - **A non-zero pad in the middle of a table (I7).** `max_back` 1. K0 (p0) has one
//!   5,000 B value (pages 1 and 2, page 2 partial at 904); K1 (p3) has none, and its
//!   close pads page 2 (the eager close); K2 (p4) has a 600 B value at head 0 (own
//!   page 5). A non-zero byte at offset 4,000 of page 2, with K0's `rhash[1]` and
//!   checksum rewritten so every page passes its page-in rules: `compact_all` is
//!   `Corruption`, the table is isolated and no table file is added. The pad is in
//!   the middle of the table: only the check made when the next range starts fresh
//!   sees it.
//! - **Two breaks of the value stream (I6)**, hashes kept valid, `compact_all` is
//!   `Corruption`:
//!   - a break on the page alone: in the boundary fixture K2 (p4)
//!     continues page 1 at offset 904 instead of page 2 at 904 (the offset
//!     is the previous range's end; the page is not);
//!   - the table's first range has `head > 0`: K0 (p0) has no range, K1
//!     (p1) continues "page 0 at 3,600" although no range ended before it.
//! - **User scans do not check I6 and I7.** `Db::verify`, `gluon-fsck`, repair and
//!   compaction inputs do. On the first test's table every value page hashes right,
//!   so a user scan lends only verified bytes: every get, `multi_get`, a full
//!   forward and reverse scan, and seek, next, prev and `seek_for_prev` at every key
//!   answer the model, with a block cache and without one.
//! - **The user iterator over interleaved (ILV) tables with no cache**
//!   (`block_cache_bytes` 0, so no `Src::Ilv` page comes from a cache): the boundary
//!   fixture, then random stores (`max_back` 1, 4 or 16; out-of-line, inline, empty
//!   and large values, overwrites and deletes over several flushes), read forward,
//!   in reverse and by seek against a `BTreeMap` model, before and after
//!   `compact_all`.
//! - **`compact_all`'s layout conversion reports load errors.** A store whose one
//!   table (L1) was written under `Runs`, reopened under `Interleaved` with no table
//!   metadata pinned; the table's footer rots after open and the table cache is
//!   emptied, so the conversion's look at the table must load it again and fails.
//!   `compact_all` must return that error; skipping the table returns `Ok` with the
//!   table unconverted.
//!
//! Seeds (the random stores): `GLUON_ILV3_SEED` replays one, else
//! `0..GLUON_ILV3_SEEDS` (default 3). Every failure names its seed.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use gluon_storage::WriteBatch;
use gluon_storage::fs::{SimFs, SimRng};
use ilv_read_util::*;

/// Key page header offsets (FORMAT.md section 5.4).
const H_N: usize = 0x04;
const H_RUN_PAGES: usize = 0x16;
const H_REND_OFF: usize = 0x2C;
const H_RHASH_OFF: usize = 0x2E;

fn le16(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// Where a key page's ILV head (`base` u32, `head` u16, reserved u16) is: `rend_off
/// + 4n` (FORMAT.md section 5.5).
fn head_off(b: &PageBuf) -> usize {
    le16(b, H_REND_OFF) + 4 * le16(b, H_N)
}

fn xxh3_file(p: &PageBuf) -> u64 {
    ilv_page_util::xxh3(p, SEED_FILE)
}

/// A closed store holding `ins` as one L0 table, flushed under
/// `Interleaved { max_back }`, and its model.
fn one_table_store(ins: &[In], max_back: u8, what: &str) -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, opts(ilv(max_back))).unwrap_or_else(|e| panic!("{what}: open: {e}"));
    let mut b = WriteBatch::new();
    let mut m = Model::new();
    for e in ins {
        b.put(&e.key, &e.value);
        m.insert(e.key.clone(), e.value.clone());
    }
    db.write(&b, true)
        .unwrap_or_else(|e| panic!("{what}: write: {e}"));
    db.flush().unwrap_or_else(|e| panic!("{what}: flush: {e}"));
    db.close().unwrap_or_else(|e| panic!("{what}: close: {e}"));
    let ts = verify_util::sim_tables(&fs);
    assert_eq!(ts.len(), 1, "{what}: fixture: one table");
    assert!(is_ilv(&ts[0]), "{what}: fixture: an ILV table");
    (fs, m)
}

/// The fixture check after planting: the reference reader refuses the
/// table at `rule` (and at no rule it checks before it on the way).
#[track_caller]
fn refused_at(fs: &SimFs, max_back: u32, rule: &str, what: &str) {
    let ts = verify_util::sim_tables(fs);
    let t = &ts[0];
    match ref_read(&pages_of(t), t.identity().seed(), Some(max_back)) {
        Err(e) => assert!(
            e.starts_with(rule),
            "{what}: fixture: the reference reader must refuse the planted table at {rule}, \
             it says: {e}"
        ),
        Ok(_) => panic!("{what}: fixture: the reference reader accepts the planted table"),
    }
}

/// `compact_all` over the planted table fails with `Corruption`, writes
/// no table file and lists the table in `bad_tables`.
fn compaction_refuses(fs: &SimFs, max_back: u8, what: &str) {
    let ts = verify_util::sim_tables(fs);
    let number = ts[0].meta.number;
    let before = table_files(fs);
    let db = open(fs, opts(ilv(max_back))).unwrap_or_else(|e| panic!("{what}: open: {e}"));
    let r = db.compact_all();
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "{what}: compact_all over the planted input must be Corruption, got {r:?}"
    );
    assert!(
        db.bad_tables().iter().any(|b| b.number == number),
        "{what}: the table is isolated: {:?}",
        db.bad_tables()
    );
    drop(db);
    assert_eq!(
        table_files(fs),
        before,
        "{what}: the failed compaction left no output"
    );
}

// ───────────────────────────── a non-zero pad mid-table (I7) ─────────────────────────────

/// The entries of the mid-table pad store (`max_back` 1): K0 5,000 B, K1 inline
/// only, K2 600 B.
fn mid_pad_ins() -> Vec<In> {
    groups(&[vec![(0, 5000)], vec![], vec![(3, 600)]], 0x77)
}

/// The mid-table pad store: page 2's pad has a non-zero byte at 4,000, and K0's
/// `rhash[1]` (page 2) and checksum match it.
fn mid_pad_store() -> (SimFs, Model) {
    let what = "mid-table pad";
    let (fs, model) = one_table_store(&mid_pad_ins(), 1, what);
    let ts = verify_util::sim_tables(&fs);
    let r = read_table(&ts[0], Some(1));
    let kp: Vec<(u32, u32, u32, u32)> = r
        .keys
        .iter()
        .map(|k| (k.page, k.base, k.head, k.covered))
        .collect();
    // K1 has no range (its base, head and covered read as 0 or absent);
    // K0 covers pages 1 and 2 from head 0, K2 page 5 from head 0.
    assert_eq!(
        (kp[0], kp[1].0, kp[2]),
        ((0, 1, 0, 2), 3, (4, 5, 0, 1)),
        "{what}: fixture: key pages (page, base, head, covered): {kp:?}"
    );
    assert_eq!(kp.len(), 3, "{what}: fixture: three key pages: {kp:?}");
    assert_eq!(
        r.covering[&2],
        vec![0],
        "{what}: fixture: page 2 is covered by K0 alone (K1's close padded it)"
    );
    edit_table(&fs, |pages, seed| {
        assert!(
            pages[2][904..].iter().all(|&x| x == 0),
            "{what}: fixture: page 2 is zero past K0's end (904)"
        );
        pages[2][4000] = 0x01;
        let h = xxh3_file(&pages[2]);
        let at = le16(&pages[0], H_RHASH_OFF) + 8;
        pages[0][at..at + 8].copy_from_slice(&h.to_le_bytes());
        reseal(&mut pages[0], seed);
    });
    refused_at(&fs, 1, "I7", what);
    (fs, model)
}

/// A non-zero pad in the middle of the table (page 2, padded by the eager close,
/// followed by a range that starts fresh) is `Corruption` for a compaction input.
#[test]
fn compaction_input_with_a_nonzero_pad_mid_table_is_corruption() {
    let (fs, _) = mid_pad_store();
    compaction_refuses(&fs, 1, "I7 mid-table: page 2's pad");
}

// ───────────────────────────── breaks of the value stream (I6) ─────────────────────────────

/// A break on the page alone: in the boundary fixture, K2 (p4) continues page 1 at
/// 904, where the range before (K0's) ended at page 2, 904: the offset is right, the
/// page is not. K2's `rhash[0]` is page 1's hash, so its covered page verifies.
#[test]
fn compaction_input_with_a_break_on_the_page_alone_is_corruption() {
    let what = "I6: break on the page alone";
    let (fs, _) = boundary_store();
    let ts = verify_util::sim_tables(&fs);
    let r = read_table(&ts[0], Some(4));
    let k2 = &r.keys[2];
    assert_eq!(
        (k2.page, k2.base, k2.head, k2.covered),
        (4, 2, 904, 1),
        "{what}: fixture: K2 continues page 2 at 904 with one covered page"
    );
    edit_table(&fs, |pages, seed| {
        let at = head_off(&pages[4]);
        assert_eq!(
            (le32(&pages[4], at), le16(&pages[4], at + 4)),
            (2, 904),
            "{what}: fixture: K2's head bytes"
        );
        pages[4][at..at + 4].copy_from_slice(&1u32.to_le_bytes());
        let h = xxh3_file(&pages[1]);
        let rh = le16(&pages[4], H_RHASH_OFF);
        pages[4][rh..rh + 8].copy_from_slice(&h.to_le_bytes());
        reseal(&mut pages[4], seed);
    });
    refused_at(&fs, 4, "I6", what);
    compaction_refuses(&fs, 4, what);
}

/// The table's first range has `head > 0`. K0 (p0) has no out-of-line value; K1 (p1)
/// had a 600 B value at head 0 (own page 2). Planted: K1 continues page 0 at 3,600
/// (`p − base` = 1, `covered` 2, so `run_pages` stays 1 and level 0's tiling holds),
/// with `rhash` = [page 0's hash, page 2's hash]. The value's last 500 bytes are
/// zero, so the planted range's end (page 2, offset 104) leaves page 2 zero after
/// it: only one part of I6 is broken: no range ended before this one.
#[test]
fn compaction_input_whose_first_range_has_a_head_is_corruption() {
    let what = "I6: the first range has head > 0";
    let mut ins = groups(&[vec![], vec![(0, 600)]], 0x1_1406);
    let v = &mut ins[16].value;
    assert_eq!(v.len(), 600, "{what}: fixture: K1's first entry");
    v[100..].fill(0);
    let (fs, _) = one_table_store(&ins, 1, what);
    let ts = verify_util::sim_tables(&fs);
    let r = read_table(&ts[0], Some(1));
    let ks: Vec<(u32, u32, u32, u32, u32)> = r
        .keys
        .iter()
        .map(|k| (k.page, k.base, k.head, k.covered, k.run_pages))
        .collect();
    assert_eq!(ks.len(), 2, "{what}: fixture: two key pages: {ks:?}");
    assert_eq!(
        (ks[0].0, ks[0].3, ks[1]),
        (0, 0, (1, 2, 0, 1, 1)),
        "{what}: fixture: K0 has no range, K1 covers its own page 2: {ks:?}"
    );
    edit_table(&fs, |pages, seed| {
        let b = &mut pages[1];
        let at = head_off(b);
        assert_eq!(
            (le32(b, at), le16(b, at + 4), le16(b, H_RUN_PAGES)),
            (2, 0, 1),
            "{what}: fixture: K1's head bytes and run_pages"
        );
        let rh = le16(b, H_RHASH_OFF);
        assert!(
            rh + 16 <= PAYLOAD_END && b[rh + 8..rh + 16].iter().all(|&x| x == 0),
            "{what}: fixture: room for a second rhash entry after the first (at {rh:#x})"
        );
        b[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
        b[at + 4..at + 6].copy_from_slice(&3600u16.to_le_bytes());
        let (h0, h2) = (xxh3_file(&pages[0]), xxh3_file(&pages[2]));
        let b = &mut pages[1];
        b[rh..rh + 8].copy_from_slice(&h0.to_le_bytes());
        b[rh + 8..rh + 16].copy_from_slice(&h2.to_le_bytes());
        reseal(b, seed);
        assert!(
            pages[2][104..].iter().all(|&x| x == 0),
            "{what}: fixture: page 2 is zero past the planted range's end (104)"
        );
    });
    refused_at(&fs, 1, "I6", what);
    compaction_refuses(&fs, 1, what);
}

// ───────────────────────────── user scans ─────────────────────────────

/// User reads do not check I6 and I7: on the mid-table pad store (every hash valid)
/// every get and a full forward scan from the first key (and the rest of
/// `check_reads`) answer the model, through a block cache and without one.
#[test]
fn user_scans_do_not_enforce_the_table_walk_rules() {
    let (fs, model) = mid_pad_store();
    let probe: Vec<Vec<u8>> = model.keys().cloned().chain([b"g9999".to_vec()]).collect();
    for cache in [1u64 << 20, 0] {
        let what = format!("mid-table pad, block_cache_bytes {cache}");
        let mut o = opts(ilv(1));
        o.block_cache_bytes = cache;
        let db = open(&fs, o).unwrap_or_else(|e| panic!("{what}: open: {e}"));
        for (k, v) in &model {
            let got = db
                .get(k)
                .unwrap_or_else(|e| panic!("{what}: get {}: {e}", String::from_utf8_lossy(k)));
            assert_eq!(
                got.as_ref(),
                Some(v),
                "{what}: get {}",
                String::from_utf8_lossy(k)
            );
        }
        // The forward scan from the first key, alone first, for a plain
        // message.
        let mut it = db
            .iter(gluon_storage::IterOptions::default())
            .unwrap_or_else(|e| panic!("{what}: iter: {e}"));
        let mut got = Vec::new();
        let r = it.seek_to_first().and_then(|()| {
            while it.valid() {
                got.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
                it.next()?;
            }
            Ok(())
        });
        assert!(
            r.is_ok(),
            "{what}: a user forward scan from the first key must not check I7 (only \
             compaction inputs, verify, fsck and repair do), got {r:?} after {} entries",
            got.len()
        );
        let want: Vec<(Vec<u8>, Vec<u8>)> =
            model.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        assert!(
            got == want,
            "{what}: the forward scan ({} entries, want {})",
            got.len(),
            want.len()
        );
        drop(it);
        check_reads(&db, &model, None, &probe, &what);
        db.close().unwrap_or_else(|e| panic!("{what}: close: {e}"));
    }
}

// ───────────────────────────── uncached reads ─────────────────────────────

/// `opts` with no block cache.
fn uncached(layout: ValueLayout) -> gluon_storage::Options {
    let mut o = opts(layout);
    o.block_cache_bytes = 0;
    o
}

/// The boundary fixture read with no block cache, then compacted (an ILV input, an
/// ILV output) and read again.
#[test]
fn uncached_reads_of_the_boundary_fixture() {
    let (fs, model) = boundary_store();
    let db = open(&fs, uncached(ilv(4))).expect("open with no block cache");
    let probe: Vec<Vec<u8>> = model.keys().cloned().chain([b"g9999".to_vec()]).collect();
    check_reads(
        &db,
        &model,
        None,
        &probe,
        "boundary fixture, no block cache",
    );
    db.compact_all().expect("compact_all");
    check_reads(
        &db,
        &model,
        None,
        &probe,
        "boundary fixture, no block cache, after compact_all",
    );
    db.close().unwrap();
    assert!(
        verify_util::sim_tables(&fs).iter().all(is_ilv),
        "every table after compact_all is ILV"
    );
}

fn ukey(i: u64) -> Vec<u8> {
    format!("u{i:04}").into_bytes()
}

fn uvalue(rng: &mut SimRng) -> Vec<u8> {
    let len = match rng.below(24) {
        0 => 0,
        1..=5 => 1 + rng.below(200),
        6..=21 => 600 + rng.below(19_400),
        _ => 65_537 + rng.below(4_000),
    } as usize;
    Mix(rng.next_u64()).bytes(len)
}

fn uncached_seed(seed: u64) {
    let ctx = |s: &str| format!("seed {seed} (GLUON_ILV3_SEED={seed}): {s}");
    let mut rng = SimRng::new(seed ^ 0x1_14C5);
    let max_back = [1u8, 4, 16][(seed % 3) as usize];
    let fs = SimFs::new();
    let mut model = Model::new();
    let probe: Vec<Vec<u8>> = (0..260).map(ukey).collect();
    for round in 0..3u64 {
        let db = open(&fs, uncached(ilv(max_back)))
            .unwrap_or_else(|e| panic!("{}", ctx(&format!("open: {e}"))));
        for _ in 0..120 {
            let k = ukey(rng.below(250));
            let mut b = WriteBatch::new();
            if rng.below(12) == 0 {
                b.delete(&k);
                model.remove(&k);
            } else {
                let v = uvalue(&mut rng);
                b.put(&k, &v);
                model.insert(k, v);
            }
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{}", ctx(&format!("write: {e}"))));
        }
        db.flush()
            .unwrap_or_else(|e| panic!("{}", ctx(&format!("flush: {e}"))));
        let what = ctx(&format!(
            "round {round}, max_back {max_back}, no block cache"
        ));
        check_reads(&db, &model, None, &probe, &what);
        db.close()
            .unwrap_or_else(|e| panic!("{}", ctx(&format!("close: {e}"))));
    }
    let ts = verify_util::sim_tables(&fs);
    assert!(
        ts.len() >= 3 && ts.iter().all(is_ilv),
        "{}",
        ctx("fixture: three or more ILV tables")
    );
    for t in &ts {
        let _ = read_table(t, Some(u32::from(max_back)));
    }
    let db = open(&fs, uncached(ilv(max_back)))
        .unwrap_or_else(|e| panic!("{}", ctx(&format!("reopen: {e}"))));
    check_reads(&db, &model, None, &probe, &ctx("reopened, no block cache"));
    db.compact_all()
        .unwrap_or_else(|e| panic!("{}", ctx(&format!("compact_all: {e}"))));
    check_reads(
        &db,
        &model,
        None,
        &probe,
        &ctx("after compact_all, no block cache"),
    );
    db.close()
        .unwrap_or_else(|e| panic!("{}", ctx(&format!("close: {e}"))));
}

/// Random stores read with no block cache.
#[test]
fn uncached_reads_against_the_model() {
    for seed in seeds(3) {
        uncached_seed(seed);
    }
}

// ───────────────────────────── conversion load errors ─────────────────────────────

/// `compact_all` under `Interleaved` over a store whose only table (L1) is a runs
/// table that fails to load must fail, not skip the table (and return `Ok` with it
/// unconverted).
#[test]
fn compact_all_conversion_surfaces_a_table_that_fails_to_load() {
    let what = "layout conversion, a table that fails to load";
    let fs = SimFs::new();
    {
        let db = open(&fs, opts(ValueLayout::Runs)).expect("open under Runs");
        let mut b = WriteBatch::new();
        for e in groups(&[vec![(0, 5000)], vec![], vec![(3, 600)]], 0x1_1407) {
            b.put(&e.key, &e.value);
        }
        db.write(&b, true).expect("write");
        db.compact_all().expect("compact_all under Runs");
        let shape = db.shape();
        assert_eq!(
            (
                shape.tables.first().copied(),
                shape.tables.get(1).copied(),
                shape.tables.len()
            ),
            (Some(0), Some(1), 2),
            "{what}: fixture: one table, in L1: {shape:?}"
        );
        db.close().expect("close");
    }
    let ts = verify_util::sim_tables(&fs);
    assert_eq!(ts.len(), 1, "{what}: fixture: one table");
    let t = &ts[0];
    assert!(
        !is_ilv(t) && t.level == 1,
        "{what}: fixture: a runs table in L1"
    );
    let mut o = opts(ilv(4));
    // No table metadata pinned: the table unloads, and its next load
    // reads its footer again.
    o.metadata_limit = Some(1);
    let db = open(&fs, o).unwrap_or_else(|e| panic!("{what}: open under Interleaved: {e}"));
    let rot = verify_util::rot_in(
        &fs,
        &t.path,
        verify_util::in_page(t.footer_page(), 0, 0xFE8),
    );
    db.empty_table_cache();
    let stats = db.table_cache_stats();
    assert!(
        stats.shells == 0 && stats.full == 0,
        "{what}: fixture: the table is not loaded: {stats:?}"
    );
    let r = db.compact_all();
    assert!(
        r.is_err(),
        "{what} ({rot:?}, the footer of {}): compact_all must return the load's error, not \
         skip the table: got {r:?}",
        t.name
    );
    drop(db);
}
