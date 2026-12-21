//! Slice IL10, implementer's test (design 06 §I.5.3, "Repair reports lost
//! bytes of value pages that no surviving key page covers"; the
//! maintainer's ruling: `TableRepair::unreferenced_value_bytes`). On the
//! shared fixture of `tests/ilv_verify_util` (read its module docs):
//!
//! - clean: 0;
//! - K0 (page 0) damaged: its own page 1 is covered by no surviving key
//!   page (4,096 bytes); page 2 is K1's carried page, so it does not
//!   count;
//! - K4 (page 6) damaged: its own page 7 is K5's carried page: 0.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_repair_unref`.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_rd_util;
mod ilv_read_util;
mod ilv_util;
mod ilv_verify_util;
mod meta_util;
mod rdel_fmt_util;
mod rdel_util;
mod verify_util;

use ilv_verify_util::named::run_repair;
use ilv_verify_util::*;

/// The fixture with key page `kp` damaged (none: clean), repaired: the
/// table's `unreferenced_value_bytes`.
fn unreferenced(kp: Option<u32>) -> u64 {
    let (fs, t, _) = shared();
    if let Some(kp) = kp {
        edit_table(&fs, |pages, _| pages[kp as usize][0x300] ^= 0x04);
    }
    let what = format!("key page {kp:?} damaged");
    let r = run_repair(&fs, opts(ilv(MAX_BACK)), false, &what);
    r.tables
        .iter()
        .find(|x| x.number == t.meta.number)
        .unwrap_or_else(|| panic!("{what}: the table is not in the report: {r:?}"))
        .unreferenced_value_bytes
}

#[test]
fn unreferenced_value_bytes_count_pages_no_surviving_key_page_covers() {
    assert_eq!(unreferenced(None), 0, "clean");
    assert_eq!(
        unreferenced(Some(KEY_PAGES[0])),
        4096,
        "K0 damaged: its own page 1 is covered by nobody (page 2 is K1's carried page)"
    );
    assert_eq!(
        unreferenced(Some(KEY_PAGES[4])),
        0,
        "K4 damaged: its own page 7 is K5's carried page"
    );
}
