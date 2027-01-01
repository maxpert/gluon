//! Shared helpers for `getpath_differential`, `getpath_race` and `getpath_canary`.
//! A file that includes this module declares `mod g3c_util; mod g4_util; mod
//! getpath_util;`. The gate helpers (`getpath_util/gate.rs`) are included on their
//! own, with `#[path]`, by the files that need them.
//!
//! Seeds: `GLUON_GETPATH_SEED` replays one seed; otherwise
//! `0..GLUON_GETPATH_SEEDS` (default per test). Every failure message names its
//! seed.

#![allow(dead_code)]

pub mod named;

use crate::g3c_util;

// ---------------------------------------------------------------------------
// Seeds, panics, threads

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `GLUON_GETPATH_SEED` replays one seed; otherwise
/// `0..GLUON_GETPATH_SEEDS` (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_GETPATH_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_GETPATH_SEEDS").unwrap_or(default)).collect()
}

/// A knob from the environment.
pub fn knob(name: &str, default: u64) -> u64 {
    env_u64(name).unwrap_or(default)
}

/// The text of a caught panic.
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "a panic with a non-string payload".to_string()
    }
}

/// The bugs planted on this thread (both canary tables), to plant on a
/// thread it spawns.
#[derive(Debug, Clone, Copy, Default)]
pub struct Planted {
    #[cfg(gluon_canary)]
    page: Option<gluon_storage::page::canary::Canary>,
    #[cfg(gluon_canary)]
    control: Option<gluon_storage::fs::control::canary::Canary>,
}

impl Planted {
    /// The bugs planted on this thread.
    pub fn here() -> Planted {
        Planted {
            #[cfg(gluon_canary)]
            page: gluon_storage::page::canary::planted(),
            #[cfg(gluon_canary)]
            control: gluon_storage::fs::control::canary::planted(),
        }
    }

    /// Plants them on this thread.
    pub fn plant(self) {
        #[cfg(gluon_canary)]
        {
            gluon_storage::page::canary::plant(self.page);
            gluon_storage::fs::control::canary::plant(self.control);
        }
    }
}

/// Shows a key: printable ASCII as is, else hex.
pub fn show(k: &[u8]) -> String {
    g3c_util::show(k)
}

/// A key of the tie family: `{i:02}tie{j:06}` (11 bytes). Keys of one
/// `i` share their first 5 bytes.
pub fn tie_key(i: usize, j: usize) -> Vec<u8> {
    format!("{:02}tie{j:06}", i % 100).into_bytes()
}

/// A deterministic value naming its key.
pub fn value(key: &[u8], tag: u64, len: usize) -> Vec<u8> {
    g3c_util::value(key, tag, len)
}
