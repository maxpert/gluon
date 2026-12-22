//! Corruption on interleaved (ILV) tables.
//!
//! - One flipped byte in each kind of page of the boundary fixture
//!   (`tests/ilv_read_util`): a key page, an own value page, a value page
//!   shared by four key pages, and the table-end pad of a page shared by
//!   two. A full scan fails with `Corruption`; a get of every key whose
//!   value does not touch the page answers right, and a get of every key
//!   whose value does is `Corruption`.
//! - A compaction checks its interleaved inputs. A planted break in the
//!   value stream (one key page's head one byte early, verify rule I6) or
//!   a non-zero pad (rule I7), each with valid page checksums and `rhash`
//!   entries (so every page passes its page-in rules), makes
//!   `compact_all` fail with `Corruption`, write no output and isolate
//!   the table.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use ilv_read_util::*;

#[test]
fn flipped_key_page() {
    flipped_byte(4, 0x100, "key page 4");
}

#[test]
fn flipped_own_value_page() {
    ilv_read_util::flipped_own_value_page();
}

#[test]
fn flipped_shared_value_page() {
    flipped_byte(2, 100, "value page 2, shared by four key pages");
}

#[test]
fn flipped_table_end_pad() {
    flipped_byte(7, 4000, "the pad of value page 7");
}

/// The header offsets the planted tables need (FORMAT.md section 5.4).
const H_N: usize = 0x04;
const H_REND_OFF: usize = 0x2C;
const H_RHASH_OFF: usize = 0x2E;

fn le16(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// `compact_all` over the planted table fails with `Corruption`, writes
/// no table file and lists the table in `bad_tables`.
fn compaction_refuses(fs: &gluon_storage::fs::SimFs, what: &str) {
    let ts = verify_util::sim_tables(fs);
    let number = ts[0].meta.number;
    let before = table_files(fs);
    let db = open(fs, opts(ilv(4))).unwrap_or_else(|e| panic!("{what}: open: {e}"));
    let e = db.compact_all().expect_err(&format!(
        "{what}: compact_all over the planted input must fail"
    ));
    assert!(
        matches!(e, Error::Corruption(_)),
        "{what}: want Corruption, got {e:?}"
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

/// Rule I7 (the unused end of a value page is zero): a non-zero byte in
/// the table-end pad of page 7, with the `rhash` entries of both covering
/// key pages (K4's second, K6's first) and their checksums rewritten to
/// match.
#[test]
fn compaction_input_with_a_nonzero_pad_is_corruption() {
    let (fs, _) = boundary_store();
    edit_table(&fs, |pages, seed| {
        pages[7][4000] = 0x01;
        let h = xxh3_file(&pages[7]);
        for (kp, j) in [(6usize, 1usize), (9, 0)] {
            let at = le16(&pages[kp], H_RHASH_OFF) + 8 * j;
            pages[kp][at..at + 8].copy_from_slice(&h.to_le_bytes());
            reseal(&mut pages[kp], seed);
        }
    });
    compaction_refuses(&fs, "I7: non-zero pad");
}

/// Rule I6 (a range that starts mid-page continues where the range before
/// it ended): K3 (page 5) starts one byte before the end of K2's range
/// (head 1,503 for 1,504); its covered pages and `rhash` are unchanged,
/// its checksum rewritten.
#[test]
fn compaction_input_with_a_stream_break_is_corruption() {
    let (fs, _) = boundary_store();
    edit_table(&fs, |pages, seed| {
        let b = &mut pages[5];
        let n = le16(b, H_N);
        let at = le16(b, H_REND_OFF) + 4 * n + 4;
        assert_eq!(le16(b, at), 1504, "fixture: K3's head");
        b[at..at + 2].copy_from_slice(&1503u16.to_le_bytes());
        reseal(b, seed);
    });
    compaction_refuses(&fs, "I6: stream break");
}

fn xxh3_file(p: &PageBuf) -> u64 {
    ilv_page_util::xxh3(p, SEED_FILE)
}
