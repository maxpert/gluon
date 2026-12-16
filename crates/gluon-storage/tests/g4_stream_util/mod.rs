//! Slice 055 (ruling 5 on the red tests): the workload of
//! `g4_util::key_pages_against_a_run_stream`, with the two choices that
//! the S3-FIFO block cache makes matter. Used by `g4_priority.rs` and
//! `g4_share.rs` only.
//!
//! - [`Stream::EveryKey`] gets every key of the `t` region in order, as
//!   `g4_util` does. A run value is 1,500 B, so a run page holds parts of
//!   about 2.7 consecutive values and is read by about 2.7 consecutive
//!   `get`s: once a miss, then hits. Under S3-FIFO (promotion out of the
//!   small queue at frequency > 0) nearly every run page of this stream
//!   moves to the main queue, so it churns main: replayed through the
//!   tool's `s3fifo-1` model with the ghost charge, it evicts every
//!   `Normal` key page loaded before it, as CLOCK did.
//! - [`Stream::OneHit`] gets a key of the `t` region only when none of the
//!   run pages its value lies on was read before: every run page it reads
//!   is read once (a miss, then an insert, never a hit). The keys' `t` key
//!   pages are still read once per key (hits). This is the one-hit stream
//!   S3-FIFO is built for: pages hit while on the small queue move to
//!   main, and a stream that is never hit leaves main alone.
//! - [`Probe::InOrder`] reads the loaded keys again in order, as
//!   `g4_util` does; [`Probe::Reversed`] in reverse order. A probe's own
//!   misses insert key pages, and at a share below 100 each such insert
//!   past the share demotes the oldest protected page, which (in order) is
//!   one the probe has yet to read. Where a demoted page goes is the
//!   implementer's choice (slice 055 §2.2; ruling 5 drops CLOCK's
//!   reference bit), and with it whether a forward probe's misses evict
//!   the pages they demote before the probe reaches them. In reverse, the
//!   protected pages (the newest) are read before any miss: the probe
//!   counts what the stream left.

#![allow(dead_code)]

use std::collections::BTreeSet;

use gluon_storage::Db;

use crate::g3d_util::LogFs;
use crate::g4_util::*;

/// Which keys of the `t` region the stream gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    /// Every key, in order (`g4_util`'s stream).
    EveryKey,
    /// Only keys none of whose run pages was read before: each run page
    /// read once.
    OneHit,
}

/// The order of the probe after the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Probe {
    InOrder,
    Reversed,
}

/// `g4_util::key_pages_against_a_run_stream` with the stream and the
/// probe given: load `keys` (twice, then all hits), the stream, then the
/// probe, with the charge invariants after each phase. `stream_pages` is
/// the distinct run pages the stream read.
#[allow(clippy::too_many_arguments)]
pub fn key_pages_against(
    db: &Db,
    log: &LogFs,
    s: &Store,
    keys: &[Vec<u8>],
    capacity: u64,
    stream: Stream,
    probe: Probe,
    ctx: &str,
) -> StreamResult {
    for _ in 0..2 {
        for k in keys {
            get_logged(db, log, s, k, ctx);
        }
    }
    let mut resident = 0u64;
    for k in keys {
        if get_logged(db, log, s, k, ctx).is_empty() {
            resident += 1;
        }
    }
    assert_eq!(
        resident,
        keys.len() as u64,
        "{ctx}: test bug: only {resident} of {} key pages stayed resident before the stream",
        keys.len()
    );
    assert_charge(db, capacity, &format!("{ctx}: after loading the key pages"));

    let t_groups = s.groups_of("t");
    let mut read: BTreeSet<u32> = BTreeSet::new();
    for &o in &t_groups {
        for k in s.keys_of(o) {
            if stream == Stream::OneHit {
                let needed = s.needed(&k);
                if needed.is_empty() || needed.iter().any(|p| read.contains(p)) {
                    continue;
                }
                read.extend(needed);
            }
            get_logged(db, log, s, &k, ctx);
        }
    }
    let stream_pages = match stream {
        Stream::EveryKey => t_groups.iter().map(|&o| s.run_pages(o)).sum(),
        Stream::OneHit => read.len() as u64,
    };
    assert_charge(db, capacity, &format!("{ctx}: after the stream"));

    let order: Vec<&Vec<u8>> = match probe {
        Probe::InOrder => keys.iter().collect(),
        Probe::Reversed => keys.iter().rev().collect(),
    };
    let mut kept = 0u64;
    for k in order {
        if get_logged(db, log, s, k, ctx).is_empty() {
            kept += 1;
        }
    }
    assert_charge(db, capacity, &format!("{ctx}: after the probe"));
    StreamResult {
        loaded: keys.len() as u64,
        kept,
        stream_pages,
        stream_key_pages: t_groups.len() as u64,
        capacity_pages: capacity_pages(capacity),
    }
}
