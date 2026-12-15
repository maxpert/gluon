//! Slice 049a §4.3: a counting `GlobalAlloc` (per thread, forwarding to
//! `System`) and the allocation tests that need it, among them the named
//! test `charge_before_section_allocation` of the `RdChargeAfterDecode`
//! canary. Included with `#[path]` by `rdel_fmt_alloc.rs` and
//! `rdel_fmt_canary.rs` only, since it installs the binary's global
//! allocator.

#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::AtomicUsize;

use gluon_storage::range_del::FragList;
use gluon_storage::table2::{Footer, FooterRd, Table2};

use crate::g1_util::{ID, Model};
use crate::g3a_util::fs_with;
use crate::rdel_fmt_util::named::{m50, o};
use crate::rdel_fmt_util::section::{
    RdTable, footer_rd, pages_for, rd_table, rd_table_raw, stream,
};
use crate::rdel_fmt_util::{Frag, fr};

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

/// 1,500 disjoint fragments with 8-byte bounds: a list whose columns
/// (`column_bytes`, about 80 KiB) dwarf what an open allocates before it
/// reads the region.
pub fn big_list() -> Vec<Frag> {
    (0..1500u64)
        .map(|i| {
            let s = format!("r{i:06}a");
            let e = format!("r{i:06}b");
            fr(s.as_bytes(), Some(e.as_bytes()), &[10_000 + i])
        })
        .collect()
}

/// What one `Table2::open_charged` of `t` allocated on this thread:
/// before `before_meta` was called, and after it returned; and the
/// footer `before_meta` saw.
pub struct OpenAllocs {
    pub before: (u64, u64),
    pub after: (u64, u64),
    pub footer: Footer,
    pub table: Table2,
}

pub fn open_counted(t: &RdTable) -> OpenAllocs {
    let (fs, p) = fs_with(&t.pages, &t.id);
    let mut before = (0, 0);
    let mut seen: Option<Footer> = None;
    arm();
    let r = Table2::open_charged(&fs, &p, t.n_pages(), t.id, &mut |f: &Footer| {
        before = take();
        // Nothing this closure allocates is the open's.
        disarm();
        seen = Some(f.clone());
        let _ = take();
        ARMED.with(|a| a.set(true));
        Ok(())
    });
    let after = take();
    disarm();
    let table = r.unwrap_or_else(|e| panic!("open_charged: {e}"));
    OpenAllocs {
        before,
        after,
        footer: seen.expect("before_meta was called"),
        table,
    }
}

/// §4.3 (`charge_before_section_allocation`): inside `open_charged`'s
/// `before_meta`, `implied_bytes` already includes `column_bytes` of the
/// footer's totals, and no byte of the list has been allocated (the open
/// allocated less than the list's columns, and nothing as large as its key
/// block); after `before_meta`, the open allocates at most the section's
/// raw pages, `memory_bytes` (the columns and the fence), the list's `Arc`
/// block and one transient as large as the fence more than the same table
/// without a section. With entries and entry-free.
pub fn charge_before_section_allocation() {
    let frags = big_list();
    for model in [m50(), Model::default()] {
        let tag = if model.is_empty() {
            "entry-free"
        } else {
            "entries"
        };
        let t = rd_table(&model, &o(), ID, &frags);
        let rd = t.footer.rd.expect("flagged");
        let col = FragList::column_bytes(u64::from(rd.fragments), u64::from(rd.seqs), rd.key_bytes);
        assert!(col > 64 << 10, "fixture: column bytes {col}");
        let a = open_counted(&t);

        // The charge first.
        let implied = Table2::implied_bytes(&a.footer, t.n_pages());
        let mut plain = a.footer.clone();
        plain.rd = None;
        let base = Table2::implied_bytes(&plain, t.n_pages());
        assert_eq!(
            implied,
            base + col,
            "{tag}: implied_bytes in before_meta includes column_bytes({}, {}, {})",
            rd.fragments,
            rd.seqs,
            rd.key_bytes
        );
        let (bytes, largest) = a.before;
        assert!(
            bytes < col && largest < rd.key_bytes,
            "{tag}: {bytes} bytes (largest {largest}) allocated before before_meta: the \
             section's list ({col} column bytes, a key block of {}) is allocated before its \
             charge",
            rd.key_bytes
        );

        // Then the decode: at most the columns and the fence, besides the
        // raw section pages the region read holds.
        let decoded = a.table.range_dels().expect("the section decodes").clone();
        let mem = decoded.memory_bytes();
        assert!(
            mem >= col,
            "{tag}: memory_bytes {mem} below column_bytes {col}"
        );
        if !model.is_empty() {
            let t0 = rd_table(&model, &o(), ID, &[]);
            let a0 = open_counted(&t0);
            let extra = a.after.0.saturating_sub(a0.after.0);
            // The raw section pages the region read holds; the list's heap
            // (`memory_bytes`: its columns and its fence); the one block
            // `Arc::new` allocates for it (the list beside the strong and
            // weak counts); and, while the fence is built, at most one
            // transient as large as the fence it keeps (`memory_bytes` less
            // the columns, `column_bytes` being exact).
            let raw = u64::from(rd.pages) * 4096;
            let arc = (size_of::<FragList>() + 2 * size_of::<AtomicUsize>()) as u64;
            let fence = mem - col;
            let allowed = raw + mem + arc + fence;
            assert!(
                extra <= allowed,
                "{tag}: the open allocated {extra} bytes more after before_meta than the table \
                 without a section; allowed {allowed} (raw pages {raw} + list {mem} + Arc block \
                 {arc} + one fence-sized transient {fence}); {} over",
                extra.saturating_sub(allowed)
            );
        }
    }
}

/// §4.3: a one-page section whose footer claims the largest totals rule 3
/// allows (each field at its maximum in turn, the combined bound kept)
/// fails with at most 64 KiB plus the section's bytes allocated during the
/// open. The stream holds one real fragment.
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
            "fixture: {what} breaks rule 3"
        );
        let rd = FooterRd {
            fragments,
            seqs,
            key_bytes,
            ..good
        };
        let t = rd_table_raw(&Model::default(), &o(), ID, &real, &s, Some(rd));
        let (fs, p) = fs_with(&t.pages, &t.id);
        arm();
        let r = Table2::open(&fs, &p, t.n_pages(), t.id);
        let (bytes, _) = take();
        disarm();
        assert!(
            matches!(r, Err(gluon_storage::Error::Corruption(_))),
            "{what}: expected Corruption, got {:?}",
            r.map(|_| "an open table")
        );
        assert!(
            bytes <= (64 << 10) + 4096,
            "{what}: the failed open allocated {bytes} bytes (at most 64 KiB + one page)"
        );
    }
}
