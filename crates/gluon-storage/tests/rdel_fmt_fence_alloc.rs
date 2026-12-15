//! Slice 049a, red-test ruling 8: `FenceIndex::build` sizes its buffers
//! exactly. Under a counting `GlobalAlloc` (per thread, forwarding to
//! `System`), a build over `n` keys allocates in total at most the bytes
//! the index keeps (`memory_bytes`) plus one transient of `4 n` bytes (the
//! head-A column), which is no more than the index's own bytes; it grows
//! and shrinks no buffer (no `realloc`), and the bytes it leaves live are
//! `memory_bytes`.
//!
//! Shapes: sequential keys (no long run), shape-3 keys (one head-B run per
//! tenant), one key at many seqs (one run of `n`), a short common prefix
//! and a long one, and every size from 1 to 70 plus a few large ones.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_fmt_fence_alloc`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use gluon_storage::fence::{FenceIndex, FenceKeys};
use gluon_storage::key::Seq;

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
    static REALLOCS: Cell<u64> = const { Cell::new(0) };
    static LIVE: Cell<i64> = const { Cell::new(0) };
}

fn note(n: usize, realloc: bool) {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = BYTES.try_with(|c| c.set(c.get() + n as u64));
        if realloc {
            let _ = REALLOCS.try_with(|c| c.set(c.get() + 1));
        }
    }
}

fn live_add(n: i64) {
    let _ = LIVE.try_with(|c| c.set(c.get() + n));
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters touch only
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size(), false);
        live_add(layout.size() as i64);
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size(), false);
        live_add(layout.size() as i64);
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size, true);
        live_add(new_size as i64 - layout.size() as i64);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        live_add(-(layout.size() as i64));
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

struct Keys(Vec<(Vec<u8>, Seq)>);

impl FenceKeys for Keys {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        &self.0[i].0
    }
    fn seq(&self, i: usize) -> Seq {
        self.0[i].1
    }
}

/// `(bytes allocated in total, reallocs, bytes left live, index)` of one
/// build over `keys`.
fn build_counted(keys: &Keys) -> (u64, u64, i64, FenceIndex) {
    BYTES.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    let before = LIVE.with(Cell::get);
    ARMED.with(|a| a.set(true));
    let f = FenceIndex::build(keys);
    ARMED.with(|a| a.set(false));
    let live = LIVE.with(Cell::get) - before;
    (BYTES.with(Cell::get), REALLOCS.with(Cell::get), live, f)
}

fn check(what: &str, keys: &Keys) {
    let n = keys.0.len() as u64;
    let (total, reallocs, live, f) = build_counted(keys);
    let kept = f.memory_bytes() as u64;
    assert_eq!(
        live, kept as i64,
        "{what} (n = {n}): live bytes vs memory_bytes"
    );
    assert_eq!(reallocs, 0, "{what} (n = {n}): a buffer grew or shrank");
    let transient = if n == 0 { 0 } else { 4 * n };
    assert!(
        transient <= kept,
        "{what} (n = {n}): the head column {transient} exceeds the index {kept}"
    );
    assert!(
        total <= kept + transient,
        "{what} (n = {n}): allocated {total}, kept {kept}, allowed transient {transient}"
    );
}

fn seq_keys(n: usize, prefix: &str) -> Keys {
    Keys(
        (0..n)
            .map(|i| (format!("{prefix}{i:08}").into_bytes(), 1))
            .collect(),
    )
}

fn shape3(tenants: u64, per: u64) -> Keys {
    let mut v = Vec::new();
    for t in 0..tenants {
        for e in 0..per {
            v.push((
                format!("tenant{t:03}:entity{e:05}:{:08}", 15).into_bytes(),
                1,
            ));
        }
    }
    Keys(v)
}

fn one_key(n: usize) -> Keys {
    Keys(
        (0..n)
            .rev()
            .map(|s| (b"same-key".to_vec(), s as Seq + 1))
            .collect(),
    )
}

#[test]
fn build_allocates_kept_bytes_and_one_head_column() {
    check("empty", &Keys(Vec::new()));
    for n in 1..=70 {
        check("sequential", &seq_keys(n, ""));
        check("one key", &one_key(n));
    }
    for n in [255, 256, 257, 1500, 4096, 4097, 20_000] {
        check("sequential", &seq_keys(n, ""));
        check("long prefix", &seq_keys(n, &"p".repeat(300)));
        check("one key", &one_key(n));
    }
    for (t, per) in [(1, 17), (20, 40), (3, 300), (50, 33)] {
        check("shape3", &shape3(t, per));
    }
}
