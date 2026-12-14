//! Slice 048a: [`DbIter`], the public forward iterator.
//!
//! Red-commit stub: every call fails (or reports nothing) until the slice
//! implements it.

use std::fmt;
use std::io;
use std::marker::PhantomData;

use super::Db;
use crate::error::{Error, Result};

/// The error every stub call returns.
pub(super) fn not_implemented() -> Error {
    Error::Io(io::Error::new(
        io::ErrorKind::Unsupported,
        "slice 048a: DbIter is not implemented yet",
    ))
}

/// A forward, bounded, snapshot-consistent iterator over a [`Db`]. Send,
/// not Sync. Borrows the `Db`, so `close` cannot run while it lives.
pub struct DbIter<'db> {
    _db: PhantomData<&'db Db>,
    // The real iterator owns a pin and buffers (drop glue); so does the stub,
    // so that callers' `drop(it)` stays meaningful.
    _held: Vec<u8>,
}

impl fmt::Debug for DbIter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DbIter").finish_non_exhaustive()
    }
}

impl DbIter<'_> {
    /// Positions at the first live key `>= lower_bound` and `< upper_bound`.
    pub fn seek_to_first(&mut self) -> Result<()> {
        Err(not_implemented())
    }

    /// The first live key `>= max(key, lower_bound)` and `< upper_bound`.
    pub fn seek(&mut self, key: &[u8]) -> Result<()> {
        let _ = key;
        Err(not_implemented())
    }

    /// The next live key. On an unpositioned or exhausted iterator: Ok,
    /// still invalid.
    // A lending cursor (the spec's name), not an `Iterator`.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<()> {
        Err(not_implemented())
    }

    /// Whether the iterator is positioned on a pair.
    pub fn valid(&self) -> bool {
        false
    }

    /// `None` when not valid. Lent until the next `&mut self` call.
    pub fn key(&self) -> Option<&[u8]> {
        None
    }

    /// `None` when not valid. Lent until the next `&mut self` call.
    pub fn value(&self) -> Option<&[u8]> {
        None
    }
}
