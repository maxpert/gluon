//! Errors returned by the storage engine.

use std::fmt;
use std::io;

/// Result type used throughout the engine.
pub type Result<T> = std::result::Result<T, Error>;

/// An engine error.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// An operating-system or simulated I/O error.
    Io(io::Error),
    /// Persisted bytes failed a checksum or a structural check.
    Corruption(String),
    /// A caller passed an invalid argument (key too long, bad option, ...).
    InvalidArgument(String),
    /// An earlier write or sync failed, so the engine can no longer promise
    /// durability. Every later write returns this until the store is reopened.
    Poisoned,
    /// Another open `Db` (in this process or another) holds the store's lock.
    Busy(String),
    /// Slice 032 (DUR-5): the file system is full (`io::ErrorKind::StorageFull`,
    /// ENOSPC). Poisons the store as any write failure does.
    NoSpace(io::Error),
    /// Slice 032: the call would write, and the store was opened with
    /// `Options::read_only`.
    ReadOnly,
    /// Slice 048a: the request would pin more reader-held memory than the
    /// budget allows (e.g. `Db::iter` once reader-held bytes reach the
    /// memtables share).
    OverBudget(String),
}

impl Error {
    pub(crate) fn corruption(msg: impl Into<String>) -> Error {
        Error::Corruption(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Corruption(m) => write!(f, "corruption: {m}"),
            Error::OverBudget(m) => write!(f, "over memory budget: {m}"),
            Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            Error::Poisoned => write!(f, "store poisoned by an earlier write failure; reopen it"),
            Error::Busy(m) => write!(f, "store busy: {m}"),
            Error::NoSpace(e) => write!(f, "no space left on the device: {e}"),
            Error::ReadOnly => write!(f, "the store was opened read-only"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) | Error::NoSpace(e) => Some(e),
            _ => None,
        }
    }
}

/// Slice 032 (DUR-5, ruling 6): an `io::Error` of kind `StorageFull`
/// (ENOSPC) becomes [`Error::NoSpace`]; every other one [`Error::Io`].
impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        if e.kind() == io::ErrorKind::StorageFull {
            Error::NoSpace(e)
        } else {
            Error::Io(e)
        }
    }
}
