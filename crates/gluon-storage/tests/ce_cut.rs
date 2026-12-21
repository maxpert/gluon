//! Slice CE, C9d (design 06 §4.6 "Table cut (Q8)"): a compaction cuts its
//! outputs on stored bytes, so a table stays `table_bytes` on disk.
//!
//! Values at a compression ratio of about 0.33 (`ce_util::third`), 6 MiB
//! raw, `table_bytes` 1 MiB, compacted into L1: every output but the last
//! (by key) is a file of at least 0.75 × `table_bytes` and at most 1.25 ×
//! `table_bytes`. Cut on raw bytes, each file would be about a third of
//! that. Once with values inline (1,500 B raw, stored about 520 B, kind 2)
//! and once out of line (6,000 B raw, stored about 2,000 B, kind 5), runs
//! and ILV. The existing `compact_all_target` keeps passing (the
//! implementer's impacted set).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ce_cut`.

mod audit_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::page::ValueKind;

use ce_util::*;

const TABLE: u64 = 1 << 20;

#[test]
fn table_bytes_holds_on_disk_at_ratio_one_third() {
    for layout in layouts() {
        for (name, len, want_kind) in [
            ("inline", 1_500usize, ValueKind::PackedValue),
            ("out of line", 6_000, ValueKind::PackedRun),
        ] {
            let what = format!("{}: {name}", lname(layout));
            let mut r = SimRng::new(0xCE_C9D0 ^ len as u64);
            let pairs: Vec<_> = (0..(6u64 << 20) / len as u64)
                .map(|i| (key(i), third(&mut r, len)))
                .collect();
            let (kd, stored) = predict(&pairs[0].1, None, MIN, C);
            assert_eq!(kd, want_kind, "{what}: fixture: the placement");
            let ratio = stored.len() as f64 / len as f64;
            assert!(
                (0.30..=0.40).contains(&ratio),
                "{what}: fixture: ratio {ratio:.3}"
            );
            let mut o = on(layout);
            o.table_bytes = TABLE;
            let mut w = o.clone();
            w.compression.codec = gluon_storage::compress::Codec::None;
            let fs = SimFs::new();
            let db = open(&fs, &w, &what);
            put_all(&db, &pairs, &what);
            db.flush().unwrap();
            db.close().unwrap();
            let db = open(&fs, &o, &what);
            db.compact_all().unwrap();
            db.close().unwrap();
            let mut outs: Vec<_> = tables(&fs).into_iter().filter(|t| t.level >= 1).collect();
            outs.sort_by(|a, b| a.footer.smallest.cmp(&b.footer.smallest));
            assert!(
                outs.iter().all(is_packed),
                "{what}: packed outputs: {}",
                describe(&outs)
            );
            let sizes: Vec<u64> = outs.iter().map(|t| t.bytes.len() as u64).collect();
            eprintln!("{what}: output sizes {sizes:?} (table_bytes {TABLE})");
            assert!(
                outs.len() >= 2,
                "{what}: fixture: the outputs were cut: {sizes:?}"
            );
            for (i, &s) in sizes[..sizes.len() - 1].iter().enumerate() {
                assert!(
                    (TABLE * 3 / 4..=TABLE * 5 / 4).contains(&s),
                    "{what}: output {i} is {s} B on disk, not about table_bytes {TABLE} B \
                     (cut on raw bytes?): {sizes:?}"
                );
            }
        }
    }
}
