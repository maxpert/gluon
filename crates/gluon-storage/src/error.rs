//! Errors returned by the storage engine.

use std::fmt;
use std::io;
use std::path::PathBuf;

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
    /// The failure itself is [`Db::background_error`](crate::Db::background_error).
    Poisoned,
    /// Another open `Db` (in this process or another) holds the store's lock.
    Busy(String),
    /// The file system is full (`io::ErrorKind::StorageFull`,
    /// ENOSPC). Poisons the store as any write failure does.
    NoSpace(io::Error),
    /// The call would write, and the store was opened with
    /// `Options::read_only`.
    ReadOnly,
    /// The request would pin more reader-held memory than the
    /// budget allows (e.g. `Db::iter` once reader-held bytes reach the
    /// memtables share).
    OverBudget(String),
    /// A file holds a format version, feature bit, kind or op
    /// this build does not read, in bytes whose magic and checksums verify.
    /// A newer build wrote it, or an older, pre-release one, whose formats
    /// have no migration; the text says which. The store is not damaged, and
    /// nothing on disk was changed: open it with the build that wrote it.
    #[non_exhaustive]
    UnsupportedVersion {
        /// The file.
        path: PathBuf,
        /// The field, for example `WAL record version`.
        what: &'static str,
        /// The value read.
        found: u64,
        /// The value this build knows (for flags, the known bits).
        supported: u64,
    },
}

/// The [`Unknown::what`] of a key page's or a footer's codec byte, and of the
/// footer's codec mask. Codec 1 (mask bit 1) is retired: only pre-release
/// builds wrote it.
pub(crate) const PAGE_CODEC: &str = "page codec";
pub(crate) const FOOTER_CODEC: &str = "footer codec";
pub(crate) const TABLE_CODEC_MASK: &str = "table codec mask";
const CODEC_RETIRED: u64 = 1;

/// Whether an [`Error::UnsupportedVersion`] is about something only older
/// builds wrote: a version below this build's, or the retired codec.
fn is_older(what: &str, found: u64, supported: u64) -> bool {
    match what {
        PAGE_CODEC | FOOTER_CODEC => found == CODEC_RETIRED,
        // Another unknown bit beside it is a newer build's.
        TABLE_CODEC_MASK => found & !supported == 1 << CODEC_RETIRED,
        _ => what.ends_with("version") && found < supported,
    }
}

impl Error {
    pub(crate) fn corruption(msg: impl Into<String>) -> Error {
        Error::Corruption(msg.into())
    }

    /// A copy with the same variant, text and `io::ErrorKind`, for an error
    /// that goes to one caller and is kept for another. An `io::Error` that
    /// wraps another error keeps only its text.
    pub(crate) fn copy(&self) -> Error {
        let io = |e: &io::Error| match e.raw_os_error() {
            Some(code) => io::Error::from_raw_os_error(code),
            None => io::Error::new(e.kind(), e.to_string()),
        };
        match self {
            Error::Io(e) => Error::Io(io(e)),
            Error::Corruption(m) => Error::Corruption(m.clone()),
            Error::InvalidArgument(m) => Error::InvalidArgument(m.clone()),
            Error::Poisoned => Error::Poisoned,
            Error::Busy(m) => Error::Busy(m.clone()),
            Error::NoSpace(e) => Error::NoSpace(io(e)),
            Error::ReadOnly => Error::ReadOnly,
            Error::OverBudget(m) => Error::OverBudget(m.clone()),
            Error::UnsupportedVersion {
                path,
                what,
                found,
                supported,
            } => Error::UnsupportedVersion {
                path: path.clone(),
                what,
                found: *found,
                supported: *supported,
            },
        }
    }

    /// An [`Error::UnsupportedVersion`] raised where the file is not known (it
    /// has an empty path) names `path`; every other error is returned as it
    /// is.
    pub(crate) fn in_file(self, path: impl FnOnce() -> PathBuf) -> Error {
        match self {
            Error::UnsupportedVersion {
                path: p,
                what,
                found,
                supported,
            } if p.as_os_str().is_empty() => Error::UnsupportedVersion {
                path: path(),
                what,
                found,
                supported,
            },
            e => e,
        }
    }
}

/// A value this build does not read, from bytes whose own checksums verify:
/// a newer build wrote it, or an older, pre-release one ([`is_older`]). A
/// value this build knows, in the wrong place, is damage and not this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Unknown {
    /// The field.
    pub what: &'static str,
    /// The value read.
    pub found: u64,
    /// The value this build knows (for flags, the known bits).
    pub supported: u64,
}

impl Unknown {
    /// The refusal of the file at `path`.
    #[cold]
    pub(crate) fn at(self, path: PathBuf) -> Error {
        Error::UnsupportedVersion {
            path,
            what: self.what,
            found: self.found,
            supported: self.supported,
        }
    }

    /// The refusal, where the file is not known: [`Error::in_file`] names
    /// it further up.
    #[cold]
    pub(crate) fn error(self) -> Error {
        self.at(PathBuf::new())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Corruption(m) => write!(f, "corruption: {m}"),
            Error::OverBudget(m) => write!(f, "over memory budget: {m}"),
            Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            Error::Poisoned => write!(
                f,
                "store poisoned by an earlier failure, which Db::background_error returns; \
                 reopen the store"
            ),
            Error::Busy(m) => write!(f, "store busy: {m}"),
            Error::NoSpace(e) => write!(f, "no space left on the device: {e}"),
            Error::ReadOnly => write!(f, "the store was opened read-only"),
            Error::UnsupportedVersion {
                path,
                what,
                found,
                supported,
            } => {
                let by = if is_older(what, *found, *supported) {
                    "an older, pre-release build; there is no migration"
                } else {
                    "a newer build"
                };
                write!(
                    f,
                    "{}: unsupported {what} {found:#x} (this build knows {supported:#x}): \
                     written by {by}; the store is unchanged",
                    path.display()
                )
            }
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

/// An `io::Error` of kind `StorageFull` (ENOSPC) becomes [`Error::NoSpace`];
/// every other one [`Error::Io`].
impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        if e.kind() == io::ErrorKind::StorageFull {
            Error::NoSpace(e)
        } else {
            Error::Io(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which unknown values the text calls an older build's.
    #[test]
    fn the_text_names_an_older_or_a_newer_build() {
        for (what, found, supported, older) in [
            ("manifest version", 1, 2, true),
            ("manifest version", 3, 2, false),
            ("table version", 2, 3, true),
            ("manifest features", 1, 0, false),
            (PAGE_CODEC, 1, 4, true),
            (PAGE_CODEC, 2, 4, false),
            (PAGE_CODEC, 5, 4, false),
            (FOOTER_CODEC, 1, 4, true),
            (TABLE_CODEC_MASK, 0b1_0010, 0b1_0000, true),
            (TABLE_CODEC_MASK, 0b0_0100, 0b1_0000, false),
            (TABLE_CODEC_MASK, 0b0_0110, 0b1_0000, false),
        ] {
            let text = Unknown {
                what,
                found,
                supported,
            }
            .error()
            .to_string();
            assert_eq!(
                (text.contains("no migration"), text.contains("newer")),
                (older, !older),
                "{text}"
            );
        }
    }

    /// A copy has the original's text and variant, and an I/O error's kind and
    /// OS code.
    #[test]
    fn a_copy_keeps_variant_text_and_kind() {
        let full = || io::Error::new(io::ErrorKind::StorageFull, "full");
        for e in [
            Error::Io(io::Error::from_raw_os_error(13)),
            Error::Io(io::Error::other("o")),
            Error::Corruption("c".into()),
            Error::InvalidArgument("i".into()),
            Error::Poisoned,
            Error::Busy("b".into()),
            Error::NoSpace(full()),
            Error::ReadOnly,
            Error::OverBudget("m".into()),
            Unknown {
                what: "w",
                found: 2,
                supported: 1,
            }
            .at(PathBuf::from("/p")),
        ] {
            let c = e.copy();
            assert_eq!(c.to_string(), e.to_string());
            assert_eq!(std::mem::discriminant(&c), std::mem::discriminant(&e));
            if let (Error::Io(a) | Error::NoSpace(a), Error::Io(b) | Error::NoSpace(b)) = (&c, &e) {
                assert_eq!((a.kind(), a.raw_os_error()), (b.kind(), b.raw_os_error()));
            }
        }
    }
}
