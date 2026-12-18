//! Slice 059c re-review 7 (`the design notes` §23), an
//! implementer's pin beside `repair_review8_boundary.rs`: when the old chain
//! stops before its tail `T` (a bad record in a middle segment), the new
//! floor segment `w` links to `T` with a `prev_end` one byte past `T`'s
//! end, so that any replay that reaches the link `w → T` stops there at a
//! boundary, before reading any record of `T`, whatever the seqs (the
//! replay-boundary rule then merges nothing of that chain on the
//! manifest-lost path).
//!
//! With `T`'s length as `prev_end` (the link before re-review 7), the link
//! held a boundary error only through the seq check, which passes when the
//! repair's `last_seq` is `T`'s last seq. Constructing that coincidence
//! needs a forged store, so the link itself is pinned: reverting the extra
//! byte fails this test.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use gluon_storage::fs::Fs;
use gluon_storage::repair::repair;

use repair_review2_util::{wal_dir, wal_segments, wal_store};
use repair_util::{arc, dir, flip, ropts, state};
use verify_util::wal_records;

fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(a)
}

#[test]
fn a_chain_stop_floor_segment_names_an_end_past_its_predecessor() {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<(u64, String, Vec<u8>)> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    assert!(segs.len() >= 3, "test bug: segments {}", segs.len());
    // A bad record in the middle segment: the chain stops before its tail.
    let (_, name, bytes) = segs[segs.len() / 2].clone();
    let recs = wal_records(&bytes);
    assert!(
        recs.len() >= 4,
        "test bug: {name} holds {} records",
        recs.len()
    );
    let (a, b) = recs[recs.len() / 2];
    flip(&*arc(&fs), &wal_dir().join(&name), ((a + b) / 2) as u64);
    let (t, _, t_bytes) = segs[segs.len() - 1].clone();

    let rep = repair(arc(&fs), dir(), &ropts()).expect("repair");
    assert!(rep.lost(), "the bad record must be reported lost");
    let w = state(&arc(&fs), dir()).log_number;
    assert!(
        w > t,
        "the new floor {w:#x} must lie above the old tail {t:#x}"
    );
    let hdr = fs
        .read_all(&wal_dir().join(format!("{w:016x}.log")))
        .expect("read the new floor segment");
    assert!(hdr.len() >= 64, "the new floor segment is {} B", hdr.len());
    let (prev, prev_end) = (u64_at(&hdr, 0x18), u64_at(&hdr, 0x20));
    assert_eq!(
        prev, t,
        "the new floor segment must link to the old chain's tail (§17 H)"
    );
    assert!(
        prev_end > t_bytes.len() as u64,
        "the new floor segment names prev_end {prev_end} in a tail of {} B: a replay across \
         the link would read the tail's records past the damage and rely on the seq check \
         alone (§23: the link must be a boundary error whatever the seqs)",
        t_bytes.len()
    );
}
