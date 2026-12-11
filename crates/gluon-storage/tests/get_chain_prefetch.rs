//! Slice 024, requirement 3: prefetch on a cached get, and
//! `GLUON_PREFETCH=0` turning it off.
//!
//! - `testing::prefetch_enabled()` is `false` exactly when
//!   `GLUON_PREFETCH=0`, and `true` when it is unset or `1`.
//! - `testing::debug_prefetches()` counts the read path's calls to
//!   `gluon_simd::prefetch_read` on this thread (debug builds; `None` in
//!   release). With prefetch on, a cache hit prefetches the block's front
//!   region (at least one call), and a hit that finds its entry also
//!   prefetches the value's line(s), so it makes more calls than a probe of
//!   the same block for an absent key. With prefetch off, none.
//! - Results are the same in every mode (also `get_chain_diff.rs`).
//!
//! The variable is read once per process, so [`prefetch_env_modes`] runs
//! [`prefetch_follows_the_env`] in a child process per mode.

mod get_chain_util;

use std::path::Path;
use std::sync::Arc;

use get_chain_util::{delta, prefetches, run_child};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::{Kind, MAX_SEQ, key_hash};
use gluon_storage::testing::{
    TableBuilder, TableOptions, open_with_cache, prefetch_enabled, table_path,
};

fn key(i: u32) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

fn value(i: u32) -> Vec<u8> {
    let mut v = format!("value{i:06}").into_bytes();
    v.resize(64 + (i as usize % 200), b'v');
    v
}

/// What this process's `GLUON_PREFETCH` asks for.
fn env_wants_prefetch() -> bool {
    std::env::var("GLUON_PREFETCH").map_or(true, |v| v.trim() != "0")
}

/// Checks `prefetch_enabled` and the prefetch counts of cached gets
/// against this process's `GLUON_PREFETCH`.
#[test]
fn prefetch_follows_the_env() {
    let on = env_wants_prefetch();
    let mode = format!("GLUON_PREFETCH={:?}", std::env::var("GLUON_PREFETCH").ok());
    assert_eq!(prefetch_enabled(), on, "{mode}: prefetch_enabled()");

    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("db")).unwrap();
    let path = table_path(Path::new("db"), 5);
    let o = TableOptions {
        block_bytes: 4096,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(&fs, &path, 5, o).unwrap();
    for i in 0..2000 {
        b.add(&key(i), u64::from(i) + 1, Kind::Value, &value(i))
            .unwrap();
    }
    b.finish().unwrap();
    let t = open_with_cache(&fs, &path, 5, 64 << 20).unwrap();
    // Warm every block.
    for i in 0..2000 {
        assert_eq!(
            t.get(&key(i), MAX_SEQ).unwrap().map(|e| e.2),
            Some(value(i))
        );
    }

    let mut checked = 0;
    for i in (0..2000).step_by(13) {
        let k = key(i);
        let pos = t.resolve_get_position(&k, MAX_SEQ);
        let (got, hit) = delta(prefetches, || t.get(&k, MAX_SEQ).unwrap());
        assert_eq!(
            got,
            Some((u64::from(i) + 1, Kind::Value, value(i))),
            "{mode}: key {i}"
        );
        // An absent key in the same block whose filter probe passes.
        let absent = (0..64)
            .map(|j| format!("key{i:06}m{j}").into_bytes())
            .find(|a| t.may_contain(key_hash(a)) && t.resolve_get_position(a, MAX_SEQ) == pos);
        let (Some(hit), Some(a)) = (hit, absent) else {
            continue;
        };
        let (got, miss) = delta(prefetches, || t.get(&a, MAX_SEQ).unwrap());
        assert_eq!(got, None, "{mode}: absent key {a:?}");
        let miss = miss.unwrap();
        if on {
            assert!(
                miss >= 1,
                "{mode}: a cache hit for an absent key made {miss} prefetches; the block's \
                 front region must be prefetched"
            );
            assert!(
                hit > miss,
                "{mode}: key {i}: a hit that finds its value made {hit} prefetches, no more \
                 than the {miss} of an absent key in the same block; the value's line(s) \
                 must be prefetched too"
            );
        } else {
            assert_eq!((hit, miss), (0, 0), "{mode}: key {i}: prefetch is off");
        }
        checked += 1;
    }
    if cfg!(debug_assertions) {
        assert!(checked >= 20, "premise: {checked} keys checked");
    }
}

/// `GLUON_PREFETCH` unset, `1` and `0`, each in its own process.
#[test]
fn prefetch_env_modes() {
    for v in [None, Some("1"), Some("0")] {
        run_child("prefetch_follows_the_env", &[("GLUON_PREFETCH", v)]);
    }
}
