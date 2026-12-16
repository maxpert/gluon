//! Slice 057 (§4.3): `StdFs::nonce` guard tests.
//!
//! `Fs::nonce` makes `store_uuid` and the table, manifest and WAL identities
//! that reject another store's files, so two draws must never repeat in
//! practice and a draw must never be the all-zero value (which is also what
//! an unwritten header reads as). These tests guard the switch from hashing a
//! counter with `RandomState` to `getrandom::u64()`; they pass before it and
//! must keep passing. A 64-bit collision among 40,000 draws has probability
//! about 4e-11, so a failure is a real defect, not flakiness.

use std::collections::HashSet;
use std::thread;

use gluon_storage::fs::{Fs, StdFs};

const THREADS: usize = 4;
const PER_THREAD: usize = 10_000;

#[test]
fn nonce_is_distinct_and_non_zero_across_threads() {
    let draws: Vec<Vec<u64>> = thread::scope(|s| {
        let handles: Vec<_> = (0..THREADS)
            .map(|_| s.spawn(|| (0..PER_THREAD).map(|_| StdFs.nonce()).collect::<Vec<u64>>()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut seen: HashSet<u64> = HashSet::with_capacity(THREADS * PER_THREAD);
    for (t, v) in draws.iter().enumerate() {
        assert_eq!(v.len(), PER_THREAD);
        for &n in v {
            assert_ne!(n, 0, "thread {t} drew a zero nonce");
            assert!(seen.insert(n), "thread {t} drew a repeated nonce {n:#018x}");
        }
    }
    assert_eq!(seen.len(), THREADS * PER_THREAD);
}

#[test]
fn separate_instances_do_not_repeat_each_others_values() {
    // `StdFs` is a unit struct, so instances share no state; interleaved
    // draws from many instances must still all differ.
    let a = StdFs;
    let b = StdFs;
    let c = a;
    let mut seen: HashSet<u64> = HashSet::new();
    for i in 0..5_000 {
        for (name, fs) in [("a", &a), ("b", &b), ("c", &c)] {
            let n = fs.nonce();
            assert_ne!(n, 0, "instance {name} draw {i} was zero");
            assert!(
                seen.insert(n),
                "instance {name} draw {i} repeated {n:#018x}"
            );
        }
    }
}

#[test]
fn nonce_bits_are_not_stuck() {
    // A degenerate source (a counter, a constant high half) would leave some
    // bit position constant over 4,096 draws. Each bit of a uniform u64 is
    // constant over that many draws with probability 2^-4095.
    let (mut and, mut or) = (u64::MAX, 0u64);
    for _ in 0..4096 {
        let n = StdFs.nonce();
        and &= n;
        or |= n;
    }
    assert_eq!(and, 0, "bits set in every draw: {and:#018x}");
    assert_eq!(or, u64::MAX, "bits clear in every draw: {:#018x}", !or);
}
