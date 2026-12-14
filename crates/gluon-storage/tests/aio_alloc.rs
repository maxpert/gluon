//! Slice 046, acceptance 8.4 (allocation): a gated read allocates nothing
//! (§4, "No allocation per op"). The engine's `get_alloc_*` bounds are
//! those targets' own.
//!
//! This binary installs a global allocator that forwards to `System` and
//! counts the allocations (`alloc`, `alloc_zeroed`, `realloc`) of the
//! thread that armed it. Each measurement is compared with the same reads
//! on the inner file system without the gate, so `SimFs`'s own reads cost
//! nothing in the comparison. The reads run past several round ends
//! (Startup rounds are 256 completions), which must not allocate either:
//! the trace is a fixed ring.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test aio_alloc`.

mod aio_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::gate::{ControlConfig, GatedFs, IoClass, with_class};
use gluon_storage::fs::{BlockBuf, Fs, ReadableFile, SimDevice, SimFs};

use aio_util::{PAGE, write_table_file};

struct Counting;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter only touches
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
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

/// The allocations `f` makes on this thread.
fn allocs(f: impl FnOnce()) -> usize {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    f();
    ARMED.with(|a| a.set(false));
    ALLOCS.with(Cell::get)
}

const N: u64 = 2_000;

fn reads(f: &dyn ReadableFile, buf: &mut [u8]) {
    for i in 0..N {
        f.read_exact_at((i % 16) * PAGE, buf).unwrap();
    }
}

fn blocks(f: &dyn ReadableFile, spare: &mut Option<BlockBuf>) {
    for i in 0..N {
        let b = f
            .read_block((i % 8) * PAGE, 2 * PAGE as usize, spare.take())
            .unwrap();
        *spare = Some(b);
    }
}

fn check(name: &str, fs: SimFs) {
    let path = Path::new("/t/000001.gtb");
    write_table_file(&fs, path, 16);
    let raw = fs.open(path).unwrap();
    let g = GatedFs::new(Arc::new(fs.clone()), ControlConfig::default());
    let gated = g.open(path).unwrap();
    let mut buf = vec![0u8; PAGE as usize];
    let mut spare = Some(raw.read_block(0, 2 * PAGE as usize, None).unwrap());
    let mut gspare = Some(gated.read_block(0, 2 * PAGE as usize, None).unwrap());
    // Warm-up: thread-locals, the first rounds.
    reads(&*raw, &mut buf);
    reads(&*gated, &mut buf);
    blocks(&*gated, &mut gspare);
    with_class(IoClass::Background, || reads(&*gated, &mut buf));

    let base = allocs(|| reads(&*raw, &mut buf));
    let fg = allocs(|| reads(&*gated, &mut buf));
    let bg = allocs(|| with_class(IoClass::Background, || reads(&*gated, &mut buf)));
    let base_blocks = allocs(|| blocks(&*raw, &mut spare));
    let fg_blocks = allocs(|| blocks(&*gated, &mut gspare));
    assert_eq!(
        (fg, bg, fg_blocks),
        (base, base, base_blocks),
        "{name}: {N} gated reads allocated (fg {fg}, bg {bg}, read_block {fg_blocks}) where \
         the ungated ones allocated ({base}, {base}, {base_blocks})"
    );
    let s = g.stats();
    assert!(s.fg.ops >= 3 * N, "{name}: fixture: {s:?}");
    assert!(
        s.rounds >= 4,
        "{name}: fixture: the reads crossed no round end: {s:?}"
    );
}

#[test]
fn a_gated_read_allocates_nothing_adaptive() {
    let fs = SimFs::new();
    fs.set_device(Some(SimDevice::mac()));
    check("SimFs with the Mac device (adaptive)", fs);
}

#[test]
fn a_gated_read_allocates_nothing_static() {
    let fs = SimFs::new();
    let path = Path::new("/t/000001.gtb");
    write_table_file(&fs, path, 16);
    let g = GatedFs::new(
        Arc::new(fs.clone()),
        ControlConfig {
            adaptive: false,
            gap_prior: 1,
        },
    );
    let raw = fs.open(path).unwrap();
    let gated = g.open(path).unwrap();
    let mut buf = vec![0u8; PAGE as usize];
    reads(&*raw, &mut buf);
    reads(&*gated, &mut buf);
    let base = allocs(|| reads(&*raw, &mut buf));
    let got = allocs(|| reads(&*gated, &mut buf));
    assert_eq!(
        got, base,
        "static mode: {N} gated reads allocated {got}, ungated {base}"
    );
}
