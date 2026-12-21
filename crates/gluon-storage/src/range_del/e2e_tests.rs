//! Slice 049d §4.6, decision 4: flush's `TooLarge` is unreachable by
//! construction (`memtable_range_del_bytes` is capped at 16 MiB, far below
//! `u32` offsets), so a `TooLarge` at flush is a bug: the flush fails and
//! the store is poisoned as for any failed flush, with no panic.
//!
//! Reached through the test hook `OFFSET_MAX` (`range_del.rs`), lowered
//! on this test's thread only (the store is `Background::Inline`, so the
//! write path and the flush run here): each `MemFrags` leaf stays under
//! the bound, so every write is accepted, while the flat list the flush
//! builds (`MemFrags::to_list`) passes it.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --lib range_del::e2e_tests`.

use std::path::Path;
use std::sync::Arc;

use super::*;
use crate::db::{Background, Db, Options};
use crate::error::Error;
use crate::fs::{Fs, SimFs};

/// The hook lowered to `n` on this thread until dropped.
struct Lowered;

impl Drop for Lowered {
    fn drop(&mut self) {
        OFFSET_MAX.with(|c| c.set(u32::MAX as usize));
    }
}

#[must_use]
fn lowered(n: usize) -> Lowered {
    OFFSET_MAX.with(|c| c.set(n));
    Lowered
}

#[test]
fn flush_too_large_poisons_without_panic() {
    let fs = SimFs::new();
    let o = Options {
        background: Background::Inline,
        reserve_bytes: Some(0),
        memtable_bytes: 4 << 20,
        ..Options::legacy_runs()
    };
    let fs_dyn: Arc<dyn Fs> = Arc::new(fs.clone());
    let db = Db::open(fs_dyn, Path::new("/db"), o).unwrap();
    // 200 disjoint fragments of 13 key bytes: 2,600 key bytes in all, at
    // most 32 to a leaf (416 bytes).
    let _l = lowered(1000);
    for i in 0..200u32 {
        let s = format!("k{i:05}");
        let e = format!("k{i:05}a");
        db.delete_range(s.as_bytes(), Some(e.as_bytes()))
            .unwrap_or_else(|e| panic!("delete_range {i}: {e}"));
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| db.flush()));
    let r = r.unwrap_or_else(|_| panic!("the flush panicked on TooLarge"));
    assert!(r.is_err(), "the flush of a list past the bound must fail");
    let w = db.put(b"after", b"x");
    assert!(
        matches!(w, Err(Error::Poisoned)),
        "a failed flush poisons the store: {w:?}"
    );
}
