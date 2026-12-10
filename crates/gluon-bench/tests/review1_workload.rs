//! Review 1 (H2, L1): YCSB E's Zipf hot set must stay put as inserts grow
//! the key space, and the scramble must spread the hot keys.

use std::collections::HashMap;

use gluon_bench::workload::{Distribution, Op, Workload, WorkloadSpec, generate};

fn spec(seed: u64) -> WorkloadSpec {
    WorkloadSpec {
        key_count: 2000,
        key_size: 16,
        value_size: 8,
        op_count: 40_000,
        distribution: Distribution::Zipf { theta: 0.99 },
        scan_len: 10,
        seed,
    }
}

/// The key a read or scan starts from.
fn start_key(op: &Op) -> Option<&Vec<u8>> {
    match op {
        Op::Read { key } => Some(key),
        Op::Scan { start, .. } => Some(start),
        _ => None,
    }
}

/// Share of the draws that went to the `k` most drawn keys, and those keys.
fn top_k(w: Workload, s: &WorkloadSpec, k: usize) -> (f64, Vec<Vec<u8>>) {
    let mut h: HashMap<Vec<u8>, u64> = HashMap::new();
    let mut total = 0u64;
    for op in generate(w, s) {
        if let Some(key) = start_key(&op) {
            *h.entry(key.clone()).or_insert(0) += 1;
            total += 1;
        }
    }
    let mut v: Vec<_> = h.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let top: Vec<_> = v.into_iter().take(k).collect();
    let share = top.iter().map(|(_, c)| c).sum::<u64>() as f64 / total as f64;
    (share, top.into_iter().map(|(k, _)| k).collect())
}

/// Index of a key of the key space (first 8 bytes are big-endian 2 * index).
fn index_of(key: &[u8]) -> u64 {
    u64::from_be_bytes(key[..8].try_into().unwrap()) / 2
}

#[test]
fn ycsb_e_keeps_its_zipf_concentration() {
    for seed in [1u64, 2, 3] {
        let s = spec(seed);
        let (c, _) = top_k(Workload::YcsbC, &s, 10);
        let (e, _) = top_k(Workload::YcsbE, &s, 10);
        assert!(c > 0.10, "seed {seed}: C top-10 share {c:.3} is not skewed");
        // E draws from a space 5% larger; its top-10 share must stay close
        // to C's (the drifting scramble gave about a third of it).
        assert!(
            e > 0.7 * c,
            "seed {seed}: E top-10 share {e:.3} against C {c:.3}"
        );
    }
}

#[test]
fn zipf_hot_keys_are_scattered_over_the_key_space() {
    // Without the scramble the hottest keys are the lowest indexes.
    for w in [Workload::YcsbC, Workload::YcsbE] {
        for seed in [1u64, 2, 3] {
            let s = spec(seed);
            let (_, keys) = top_k(w, &s, 10);
            let max = keys.iter().map(|k| index_of(k)).max().unwrap();
            assert!(
                max >= s.key_count / 4,
                "seed {seed} {w}: the ten hottest keys all have index < {max}: no scramble"
            );
        }
    }
}
