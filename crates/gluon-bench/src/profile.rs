//! Reading CPU profiles: top frames by self time, and lock waits.
//!
//! `scripts/profile` records with `samply` (macOS) or `perf` (Linux) and
//! converts the result to **folded stacks**, the common text form of
//! `stackcollapse-perf.pl` and `inferno-collapse-*`: one stack per line,
//! frames from root to leaf joined by `;`, then a space and a sample count.
//! Frame names may contain spaces; the count is after the last space.
//! Blank lines are ignored. Lines with the same stack add up.
//!
//! Contract (pinned by `tests/threaded.rs`):
//!
//! - A frame's **self samples** are the samples of the stacks whose leaf it
//!   is. [`top_self_frames`] returns the `n` frames with the most self
//!   samples, most first, ties by frame name ascending, with
//!   `self_fraction = self_samples / total samples`.
//! - [`lock_wait`] classifies each stack by the frame nearest its leaf whose
//!   name, with its generic arguments removed, contains a mutex-wait or
//!   rwlock-wait marker ([`MUTEX_WAIT`], [`RWLOCK_WAIT`]); a stack with no
//!   such frame is not a wait. Time per op
//!   is `samples × sample_interval_ns / ops`, and 0 when `ops == 0`.
//! - [`fold_sample_output`] converts macOS `sample` text to this form.
//! - Malformed input (a line without a count, a count that is not a `u64`,
//!   an empty stack, a total that overflows `u64`) is `Err`, never a panic.

/// Substrings that mark a frame as a mutex wait. The first two are the
/// POSIX names; the others are Rust's `std::sync::Mutex` slow path, which
/// is what the engine's `Mutex`es call (on macOS it parks in
/// `__ulock_wait`, which shows no mutex name of its own), as the demangler
/// prints it: v0 `<std::sys::sync::mutex::futex::Mutex>::lock_contended` and
/// legacy `std::sys::sync::mutex::futex::Mutex::lock_contended`.
///
/// Markers are matched against a frame with its generic arguments removed
/// (see [`lock_wait`]), so a frame that merely names a lock type in its
/// generics, such as `MutexGuard` drop glue, matches none of them.
pub const MUTEX_WAIT: &[&str] = &[
    "pthread_mutex_lock",
    "psynch_mutexwait",
    "Mutex>::lock_contended",
    "Mutex::lock_contended",
];

/// Substrings that mark a frame as a rwlock wait: the POSIX names, and
/// std's `RwLock` slow paths in their v0 (`<..::RwLock>::read_contended`)
/// and legacy (`..::RwLock::read_contended`) demangled forms.
pub const RWLOCK_WAIT: &[&str] = &[
    "pthread_rwlock_rdlock",
    "pthread_rwlock_wrlock",
    "psynch_rw_rdlock",
    "psynch_rw_wrlock",
    "RwLock>::read_contended",
    "RwLock>::write_contended",
    "RwLock::read_contended",
    "RwLock::write_contended",
];

/// A frame that is a wait on a dispatch semaphore, which is how a thread
/// parks on macOS. It is a rwlock wait only under [`RWLOCK_CONTEXT`]; any
/// other park (a channel, `thread::scope`, a background thread's idle wait)
/// is not a lock wait (review 1, M6).
pub const SEMAPHORE_WAIT: &[&str] = &["_dispatch_semaphore_wait"];

/// Frames that, anywhere above a [`SEMAPHORE_WAIT`] frame, make it a rwlock
/// wait: Rust's `RwLock` itself, or the engine's memtable, the one user of
/// an `RwLock` in M0, whose slow path is inlined into its own frames
/// (demangled `<gluon_storage::memtable::Memtable>::insert`). Matched, like
/// the wait markers, with generic arguments removed, so `Arc<RwLock<T>>`
/// is not a context.
pub const RWLOCK_CONTEXT: &[&str] = &["RwLock", "rwlock::queue", "memtable::Memtable"];

use std::collections::BTreeMap;

/// One parsed line: frames from root to leaf, and its sample count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldedStack {
    /// Frames, root first.
    pub frames: Vec<String>,
    /// Samples.
    pub samples: u64,
}

/// A frame's self time.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameCost {
    /// Frame name.
    pub frame: String,
    /// Samples with this frame as the leaf.
    pub self_samples: u64,
    /// `self_samples / total samples`.
    pub self_fraction: f64,
}

/// Lock waits found in a profile.
#[derive(Debug, Clone, PartialEq)]
pub struct LockWait {
    /// Every sample in the profile.
    pub total_samples: u64,
    /// Samples blocked in a mutex.
    pub mutex_samples: u64,
    /// Samples blocked in a rwlock.
    pub rwlock_samples: u64,
    /// `mutex_samples × sample_interval_ns / ops`.
    pub mutex_ns_per_op: f64,
    /// `rwlock_samples × sample_interval_ns / ops`.
    pub rwlock_ns_per_op: f64,
}

/// Parses folded stacks, one entry per non-blank line, in input order.
pub fn parse_folded(text: &str) -> Result<Vec<FoldedStack>, String> {
    let mut out = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let at = |msg: &str| format!("line {}: {msg}", n + 1);
        // The count is after the last space; frame names may hold spaces.
        let (stack, count) = line.rsplit_once(' ').ok_or_else(|| at("no sample count"))?;
        let samples: u64 = count
            .parse()
            .map_err(|_| at(&format!("bad sample count {count:?}")))?;
        if stack.is_empty() {
            return Err(at("empty stack"));
        }
        out.push(FoldedStack {
            frames: stack.split(';').map(str::to_string).collect(),
            samples,
        });
    }
    Ok(out)
}

fn total_samples(stacks: &[FoldedStack]) -> Result<u64, String> {
    stacks.iter().try_fold(0u64, |t, s| {
        t.checked_add(s.samples)
            .ok_or_else(|| "total sample count overflows u64".to_string())
    })
}

/// The `n` frames with the most self samples.
pub fn top_self_frames(text: &str, n: usize) -> Result<Vec<FrameCost>, String> {
    let stacks = parse_folded(text)?;
    let total = total_samples(&stacks)?;
    let mut by_leaf: BTreeMap<&str, u64> = BTreeMap::new();
    for s in &stacks {
        if let Some(leaf) = s.frames.last() {
            // Cannot overflow: the total fits in u64.
            *by_leaf.entry(leaf).or_insert(0) += s.samples;
        }
    }
    let mut frames: Vec<(&str, u64)> = by_leaf.into_iter().filter(|&(_, c)| c > 0).collect();
    // BTreeMap order is by name; a stable sort keeps it for equal counts.
    frames.sort_by_key(|a| std::cmp::Reverse(a.1));
    Ok(frames
        .into_iter()
        .take(n)
        .map(|(frame, self_samples)| FrameCost {
            frame: frame.to_string(),
            self_samples,
            self_fraction: self_samples as f64 / total as f64,
        })
        .collect())
}

enum Wait {
    Mutex,
    RwLock,
}

/// `frame` without its generic arguments: every `<...>` that follows an
/// identifier or a `::` (`Vec<u8>`, `drop_glue::<T>`) is dropped, nested
/// ones included, while a `<` that opens a qualified path (`<T>::f`,
/// `<T as Trait>::f`) is kept. The `>` of a `->` does not close a group.
/// Unbalanced input drops whatever follows the unclosed `<`.
fn without_generics(frame: &str) -> String {
    let mut out = String::with_capacity(frame.len());
    let mut depth = 0usize;
    let mut prev: Option<char> = None;
    for c in frame.chars() {
        if depth > 0 {
            match c {
                '<' => depth += 1,
                '>' if prev != Some('-') => depth -= 1,
                _ => {}
            }
        } else if c == '<' && prev.is_some_and(|p| p.is_alphanumeric() || p == '_' || p == ':') {
            depth = 1;
            // A turbofish leaves `drop_glue::`; drop the `::` too.
            if out.ends_with("::") {
                out.truncate(out.len() - 2);
            }
        } else {
            out.push(c);
        }
        prev = Some(c);
    }
    out
}

fn classify(stack: &FoldedStack) -> Option<Wait> {
    let frames: Vec<String> = stack.frames.iter().map(|f| without_generics(f)).collect();
    (0..frames.len()).rev().find_map(|i| {
        let f = &frames[i];
        if MUTEX_WAIT.iter().any(|m| f.contains(m)) {
            Some(Wait::Mutex)
        } else if RWLOCK_WAIT.iter().any(|m| f.contains(m))
            || (SEMAPHORE_WAIT.iter().any(|m| f.contains(m))
                && frames[..i]
                    .iter()
                    .any(|a| RWLOCK_CONTEXT.iter().any(|c| a.contains(c))))
        {
            Some(Wait::RwLock)
        } else {
            None
        }
    })
}

/// Mutex and rwlock waits in a profile sampled every `sample_interval_ns`
/// over a run of `ops` ops.
pub fn lock_wait(text: &str, sample_interval_ns: u64, ops: u64) -> Result<LockWait, String> {
    let stacks = parse_folded(text)?;
    let total_samples = total_samples(&stacks)?;
    let (mut mutex_samples, mut rwlock_samples) = (0u64, 0u64);
    for s in &stacks {
        match classify(s) {
            Some(Wait::Mutex) => mutex_samples += s.samples,
            Some(Wait::RwLock) => rwlock_samples += s.samples,
            None => {}
        }
    }
    let per_op = |samples: u64| {
        if ops == 0 {
            0.0
        } else {
            samples as f64 * sample_interval_ns as f64 / ops as f64
        }
    };
    Ok(LockWait {
        total_samples,
        mutex_samples,
        rwlock_samples,
        mutex_ns_per_op: per_op(mutex_samples),
        rwlock_ns_per_op: per_op(rwlock_samples),
    })
}

// ---------------------------------------------------------------------------
// Conversion from macOS `sample`

/// Frames of a thread that is idle by design, not working or waiting for a
/// lock: the driver parked in `pthread_join`, and the paced writer's
/// `nanosleep` while it is ahead of the readers.
const IDLE_FRAMES: &[&str] = &["_pthread_join", "nanosleep"];

/// A readable name for a Rust symbol, legacy (`_ZN...E`) or v0 (`_R...`):
/// `rustc_demangle`'s alternate form (`{:#}`), which keeps generics and
/// drops the legacy hash and the v0 crate disambiguators. Anything that is
/// not a valid Rust symbol is returned unchanged. Never panics.
pub fn demangle(sym: &str) -> String {
    format!("{:#}", rustc_demangle::demangle(sym))
}

/// Converts the call graph of `/usr/bin/sample` output to folded stacks.
///
/// `sample` prints a tree: each line is `<tree marks><count> <symbol>  (in
/// <image>) + <offset>  [<address>]`, and a node's count includes its
/// children's. A node's self samples are its count minus its children's;
/// each node with self samples becomes one folded line whose first frame is
/// the thread. Nodes are nested by the column of their count. Anything
/// after the call graph (the "Total number in stack" tables) is ignored.
pub fn fold_sample_output(text: &str) -> Result<String, String> {
    struct Node {
        col: usize,
        count: u64,
        children: u64,
        name: String,
    }
    let mut lines = text.lines();
    if !lines.any(|l| l.trim() == "Call graph:") {
        return Err("no \"Call graph:\" section in the sample output".to_string());
    }
    let mut stack: Vec<Node> = Vec::new();
    let mut first_col = usize::MAX;
    let mut folded: BTreeMap<String, u64> = BTreeMap::new();

    fn pop(stack: &mut Vec<Node>, folded: &mut BTreeMap<String, u64>) -> Result<(), String> {
        let Some(node) = stack.pop() else {
            return Ok(());
        };
        let own = node
            .count
            .checked_sub(node.children)
            .ok_or_else(|| format!("children of {:?} exceed its count", node.name))?;
        // The driver thread parked in `pthread_join` waiting for the worker
        // threads is idle, not work; dropping it keeps it from topping every
        // profile.
        let idle = IDLE_FRAMES
            .iter()
            .any(|f| node.name == *f || stack.iter().any(|n| n.name == *f));
        if own > 0 && !idle {
            let mut path: Vec<&str> = stack.iter().map(|n| n.name.as_str()).collect();
            path.push(&node.name);
            *folded.entry(path.join(";")).or_insert(0) += own;
        }
        if let Some(parent) = stack.last_mut() {
            parent.children += node.count;
        }
        Ok(())
    }

    for line in lines {
        if line.trim().is_empty() {
            // The call graph ends at a blank line followed by the tables;
            // blank lines inside it do not occur, so stop here.
            if !stack.is_empty() {
                break;
            }
            continue;
        }
        let Some(col) = line.find(|c: char| c.is_ascii_digit()) else {
            continue;
        };
        if !line[..col].chars().all(|c| " +!:|".contains(c)) {
            continue;
        }
        let rest = &line[col..];
        let digits = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        let count: u64 = rest[..digits]
            .parse()
            .map_err(|_| format!("bad sample count in {line:?}"))?;
        let body = rest[digits..].trim_start();
        // The symbol ends at "  (in " or at " + <offset>" or " [0x".
        let name = body
            .split("  (in ")
            .next()
            .unwrap_or(body)
            .split(" + ")
            .next()
            .unwrap_or(body)
            .split("  [0x")
            .next()
            .unwrap_or(body)
            .trim();
        // A thread line reads "Thread_123   DispatchQueue_1: name"; keep
        // the first word. Frame names never contain two spaces.
        let name = name.split("   ").next().unwrap_or(name).trim();
        let name = if name.is_empty() { "???" } else { name };
        if first_col == usize::MAX {
            first_col = col;
        }
        let name = if col == first_col && name.starts_with("Thread_") {
            // Thread ids differ per run; stacks of all threads merge.
            "Thread".to_string()
        } else {
            demangle(name)
        };
        while stack.last().is_some_and(|n| n.col >= col) {
            pop(&mut stack, &mut folded)?;
        }
        stack.push(Node {
            col,
            count,
            children: 0,
            name: name.replace(';', ":"),
        });
    }
    while !stack.is_empty() {
        pop(&mut stack, &mut folded)?;
    }
    let mut out = String::new();
    for (path, n) in folded {
        out.push_str(&path);
        out.push(' ');
        out.push_str(&n.to_string());
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::without_generics;

    #[test]
    fn without_generics_keeps_paths_and_drops_arguments() {
        for (frame, want) in [
            (
                "<std::sys::sync::mutex::futex::Mutex>::lock_contended",
                "<std::sys::sync::mutex::futex::Mutex>::lock_contended",
            ),
            (
                "<std::sync::poison::rwlock::RwLock<u8>>::read",
                "<std::sync::poison::rwlock::RwLock>::read",
            ),
            (
                "<alloc::sync::Arc<std::sync::poison::rwlock::RwLock<u8>>>::clone",
                "<alloc::sync::Arc>::clone",
            ),
            (
                "core::ptr::drop_glue::<std::sync::poison::mutex::MutexGuard<u8>>",
                "core::ptr::drop_glue",
            ),
            (
                "core::ptr::drop_in_place<std::sync::poison::mutex::MutexGuard<u8>>",
                "core::ptr::drop_in_place",
            ),
            (
                "<a::B as core::iter::Iterator>::next",
                "<a::B as core::iter::Iterator>::next",
            ),
            ("f::<fn() -> u8>::g", "f::g"),
            ("x::<unclosed", "x"),
            ("pread", "pread"),
            ("", ""),
        ] {
            assert_eq!(without_generics(frame), want, "{frame:?}");
        }
    }
}
