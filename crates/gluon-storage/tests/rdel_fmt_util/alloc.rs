//! A counting `GlobalAlloc` (per thread, forwarding to `System`) and the
//! allocation test of a hostile section that needs it. Included with `#[path]`,
//! since it installs the binary's global allocator.

#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use crate::rdel_fmt_util::fr;
use crate::rdel_fmt_util::section::{footer_rd, pages_for, rd_table_raw, stream};
use crate::table_util::{Error, FooterRd, ID, Model, Table, fs_with};

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
    static LARGEST: Cell<u64> = const { Cell::new(0) };
}

fn note(n: usize) {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = BYTES.try_with(|c| c.set(c.get() + n as u64));
        let _ = LARGEST.try_with(|c| c.set(c.get().max(n as u64)));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters touch only
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Starts counting on this thread (bytes allocated, largest allocation).
pub fn arm() {
    BYTES.with(|c| c.set(0));
    LARGEST.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
}

/// `(bytes allocated, largest allocation)` since [`arm`] or the last
/// `take`, and restarts the count.
pub fn take() -> (u64, u64) {
    let r = (BYTES.with(Cell::get), LARGEST.with(Cell::get));
    BYTES.with(|c| c.set(0));
    LARGEST.with(|c| c.set(0));
    r
}

/// Stops counting.
pub fn disarm() {
    ARMED.with(|a| a.set(false));
}

/// A one-page section whose footer claims the largest totals its page allows
/// (each field at its maximum in turn, the combined bound kept) fails with at
/// most 64 KiB plus the section's bytes allocated during the open. The stream
/// holds one real fragment.
pub fn hostile_totals_cannot_size_an_allocation() {
    let real = vec![fr(b"a", Some(b"b"), &[7])];
    let s = stream(&real);
    assert_eq!(pages_for(s.len()), 1);
    let good = footer_rd(&real, 1);
    // cap = 4,064: fragments × 11 <= cap, seqs × 8 <= cap, key_bytes <=
    // cap, key_bytes + 8 seqs + 3 fragments <= cap.
    let claims: [(&str, u32, u32, u64); 3] = [
        ("rd_fragments 369", 369, 369, 5),
        ("rd_seqs 507", 1, 507, 5),
        ("rd_key_bytes 4,053", 1, 1, 4053),
    ];
    for (what, fragments, seqs, key_bytes) in claims {
        let cap = 4064u64;
        assert!(
            u64::from(fragments) * 11 <= cap
                && u64::from(seqs) * 8 <= cap
                && key_bytes + 8 * u64::from(seqs) + 3 * u64::from(fragments) <= cap,
            "fixture: {what} breaks the bounds on the totals"
        );
        let rd = FooterRd {
            fragments,
            seqs,
            key_bytes,
            ..good
        };
        let t = rd_table_raw(&Model::default(), ID, &real, &s, Some(rd));
        let (fs, p) = fs_with(&t.pages, &t.id);
        let file = fs.open(&p).unwrap();
        arm();
        let r = Table::open(file, t.n_pages(), &t.id);
        let (bytes, _) = take();
        disarm();
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{what}: expected Corruption, got {:?}",
            r.map(|_| "an open table")
        );
        assert!(
            bytes <= (64 << 10) + 4096,
            "{what}: the failed open allocated {bytes} bytes (at most 64 KiB + one page)"
        );
    }
}
