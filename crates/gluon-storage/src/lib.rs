//! An embedded key-value storage engine for one process on one machine. It
//! is a log-structured merge tree (LSM): writes go to a log and to memory,
//! and background threads sort them into immutable table files.
//!
//! Keys and values are bytes. A key is at most 1 KiB and a value at most
//! 64 MiB. Keys are ordered as unsigned byte strings.
//!
//! # Example
//!
//! ```
//! use std::path::Path;
//! use std::sync::Arc;
//!
//! use gluon_storage::fs::StdFs;
//! use gluon_storage::{Db, IterOptions, Options, WriteBatch};
//!
//! fn main() -> gluon_storage::Result<()> {
//! #   let tmp = std::env::temp_dir().join(format!("gluon-doc-{}", std::process::id()));
//! #   std::fs::create_dir_all(&tmp)?;
//! #   std::env::set_current_dir(&tmp)?;
//!     // Opens the store in `my-store`, or creates it.
//!     let db = Db::open(Arc::new(StdFs), Path::new("my-store"), Options::default())?;
//!
//!     // By default this does not sync the log: a power loss can lose the write.
//!     db.put(b"apple", b"1")?;
//!     assert_eq!(db.get(b"apple")?, Some(b"1".to_vec()));
//!
//!     // A batch is applied whole or not at all. `true` syncs the log.
//!     let mut batch = WriteBatch::new();
//!     batch.put(b"banana", b"2").put(b"cherry", b"3").delete(b"apple");
//!     db.write(&batch, true)?;
//!
//!     // The keys from "b" on, in order.
//!     let mut keys = Vec::new();
//!     let mut it = db.iter(IterOptions::default().lower_bound(b"b"))?;
//!     it.seek_to_first()?;
//!     while let Some(key) = it.key() {
//!         keys.push(key.to_vec());
//!         it.next()?;
//!     }
//!     assert_eq!(keys, [b"banana".to_vec(), b"cherry".to_vec()]);
//!     drop(it); // It borrows the store.
//!
//!     // Syncs the log and reports any background error.
//!     db.close()?;
//! #   std::env::set_current_dir(std::env::temp_dir())?;
//! #   std::fs::remove_dir_all(&tmp)?;
//!     Ok(())
//! }
//! ```
//!
//! A new store also writes a reserve file, 256 MiB at the defaults. It keeps
//! disk space free, so that a store whose disk filled up can be opened again
//! ([`Options::reserve_bytes`]).
//!
//! # Durability
//!
//! **Writes do not sync by default.** [`Db::put`], [`Db::delete`] and
//! [`Db::delete_range`] return once the write is in the log and in memory. A
//! power loss can lose such a write. There are three ways to sync:
//!
//! - set [`Options::sync_writes`]: each of those three calls then syncs the
//!   log before it returns;
//! - pass `sync = true` to [`Db::write`], for one batch;
//! - call [`Db::sync_wal`], which makes every write so far durable.
//!
//! **A failed write or sync poisons the store.** The call returns the error,
//! and every later write returns [`Error::Poisoned`]. Reads keep working.
//! Close the store, fix the cause and open it again: the open recovers what
//! is on disk.
//!
//! **End with [`Db::close`].** It stops the background threads, syncs the log
//! and returns the first background error. Dropping the [`Db`] stops the
//! threads too, but it does not sync the log and reports nothing.
//!
//! # Snapshots and iterators
//!
//! [`Db::snapshot`] returns a [`Snapshot`]: a read view of the store as it is
//! now. Read it with [`Db::get_at`], [`Db::scan_at`] or
//! [`IterOptions::snapshot`].
//!
//! [`Db::iter`] returns a [`DbIter`], a cursor that moves forward and
//! backward between optional bounds. [`Db::scan`] returns a range of pairs at
//! once. [`Db::scan_into`] does the same into a [`RangeBuf`], one buffer for all
//! rows that you can use again, and is the fastest way to copy many ranges.
//!
//! Do not hold a snapshot or an iterator longer than needed. A snapshot keeps old
//! versions on disk, and an iterator keeps replaced table files on disk.
//!
//! # Reads without a copy
//!
//! [`Db::get`], [`Db::multi_get`], [`Db::get_part`] and [`Db::scan_into`] copy
//! what they return. [`Db::get_pinned`], [`Db::multi_get_pinned`],
//! [`Db::get_part_pinned`], [`Db::scan_pinned`] and [`Db::scan_rev_pinned`], which
//! starts at the last row, return the same values where the
//! block cache holds them, as a [`PinnedValue`] or in [`PinnedRows`]. They are the
//! faster calls when values are long, or when the caller looks at them and lets
//! them go. While such a result lives, it keeps its blocks in memory, outside the
//! memory budget.
//!
//! # Range deletes
//!
//! [`Db::delete_range`] deletes every key in `[start, end)`, or every key from
//! `start` on, as one operation. [`WriteBatch::delete_range`] does the same in
//! a batch. If more range deletes gather than one compaction can hold in
//! memory, writes return [`Error::OverBudget`]; [`Db::delete_range`] says when
//! that happens and what to do.
//!
//! # Memory budget
//!
//! [`Options::memory_budget`] bounds the engine's in-memory structures:
//! memtables, block cache, table metadata and the buffers of background work.
//! What a read returns belongs to the caller and is not part of it.
//! [`Options::entry_cache_share`] of the block cache holds single rows that are
//! read again and again.
//! The default, 256 MiB, is also the minimum. [`Db::memory_usage`] shows each
//! share.
//!
//! The budget is not a bound on the memory of the process: the system
//! allocator may keep freed memory. One batch larger than the memtables'
//! share is still accepted, and can take the total past the budget until it is
//! flushed.
//!
//! # Compression
//!
//! Keys and values are compressed by default, in small blocks, where that saves
//! space. [`Options::compression`] holds the settings; this turns it off:
//!
//! ```
//! use gluon_storage::{Codec, Options};
//!
//! let mut options = Options::default();
//! options.compression.codec = Codec::None;
//! ```
//!
//! # Background work and errors
//!
//! Flushes and compactions run on threads that the [`Db`] owns
//! ([`Options::background`]). A write waits when they fall behind.
//! [`Db::stats`] counts these waits and the work done.
//!
//! A flush or compaction that fails poisons the store, as a failed write does.
//! [`Db::background_error`] returns the first failure at any time, and
//! [`Db::close`] returns it at the end. A compaction that finds a damaged
//! table does not poison the store: it sets the table aside, and
//! [`Db::bad_tables`] lists it.
//!
//! # Verify, checkpoint and repair
//!
//! - [`Db::verify`] reads every live file of an open store and reports what is
//!   damaged. It changes nothing.
//! - [`Db::checkpoint`] writes a consistent copy of an open store to a new
//!   directory. On the same file system the copy shares table files with the
//!   store through hard links, so it does not protect against a failing disk.
//! - [`repair::repair`] rebuilds a closed store from what still verifies. It
//!   moves the original files to `lost/` and reports what was lost.
//!
//! # Supported platforms
//!
//! Unix only: the file system layer uses Unix APIs. Some parts have had
//! limited testing:
//!
//! - The speed of the AVX2 and AVX-512 code has not been measured. Each is
//!   selected on CPUs that support it.
//! - Power loss has been tested in a simulator ([`fs::SimFs`]), not on real
//!   hardware.
//! - `O_DIRECT` on Linux ([`fs::StdFs::uncached`]) has had only light testing.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod batch;
mod bounds;
pub mod budget;
#[doc(hidden)]
pub mod cache;
mod coding;
mod compaction;
#[doc(hidden)]
pub mod compress;
pub mod db;
#[doc(hidden)]
pub mod entry_cache;
pub mod error;
#[doc(hidden)]
pub mod fence;
mod frame;
pub mod fs;
mod iter;
pub mod key;
#[doc(hidden)]
pub mod manifest;
#[doc(hidden)]
pub mod memtable;
#[doc(hidden)]
pub mod page;
mod pinned;
#[doc(hidden)]
pub mod pipeline;
#[doc(hidden)]
pub mod planted;
#[doc(hidden)]
pub mod range_del;
pub mod repair;
#[doc(hidden)]
pub mod table;
#[doc(hidden)]
pub mod table_base;
pub mod table_cache;
pub mod verify;
#[doc(hidden)]
pub mod wal;

pub use batch::WriteBatch;
pub use db::{
    Background, Codec, CompressionOptions, Db, DbIter, IterOptions, Options, RangeBuf, Snapshot,
};
pub use error::{Error, Result};
pub use pinned::{PinnedRows, PinnedValue};
