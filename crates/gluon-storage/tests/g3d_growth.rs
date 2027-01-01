//! A compaction reads its inputs in reads of 64 pages from the first one on.
//!
//! How the reads of a scan grow, and that a seek or a turn makes them small again,
//! is in `frame_scan_reads.rs`; from table to table, in `g3d_scan_hint.rs`.

mod g3c_util;

use std::sync::Arc;

use g3c_util::IoFs;
use gluon_storage::Db;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};

const MOST: usize = 64;
const PAGE: usize = 4096;

#[test]
fn compaction_reads_its_inputs_in_64_page_spans_from_the_first_read() {
    let mut o = gluon_storage::Options::plain();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.background = Background::Inline;
    let sim = SimFs::new();
    {
        let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), o.clone()).unwrap();
        for part in 0..2 {
            for i in (part..12_000u64).step_by(2) {
                let k = format!("user{i:012}").into_bytes();
                db.put(&k, &g3c_util::value(&k, i, 100)).unwrap();
            }
            db.flush().unwrap();
        }
        assert_eq!(db.shape().tables[0], 2, "two L0 tables");
        db.close().unwrap();
    }
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    // Frames of short values have a page each.
    let (mut want, mut out) = (Vec::new(), 0);
    for t in g3c_util::assert_store(&fs, "inputs") {
        let pages = t.table.frames.len();
        assert!(pages > 2 * MOST, "{pages} pages");
        out += pages;
        want.extend((0..pages).step_by(MOST).map(|p| (p, MOST.min(pages - p))));
    }
    let io = IoFs::logging(fs);
    let db = Db::open(io.arc(), g3c_util::dir(), o).unwrap();
    db.check_table_cache().unwrap();
    io.take_log();
    db.compact().unwrap();
    let mut got: Vec<_> = io
        .take_log()
        .iter()
        .map(|r| (r.offset as usize / PAGE, r.len as usize / PAGE))
        // The output is loaded once it is written: what lies behind its frames.
        .filter(|r| r.0 < out)
        .collect();
    // The two inputs are read in turn.
    got.sort();
    want.sort();
    assert_eq!(got, want, "(first page, pages) of each read");
    db.close().unwrap();
}
