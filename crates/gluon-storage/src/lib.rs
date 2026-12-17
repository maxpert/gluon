//! Gluon storage engine: a SIMD-first LSM key-value store.
//!
//! M0 work in progress; see `the design notes`.

// Modules land package by package; some items have no caller yet.
#![allow(dead_code)]

pub mod batch;
mod block;
mod bounds;
pub mod budget;
#[doc(hidden)]
pub mod cache;
mod coding;
mod compaction;
pub mod db;
#[doc(hidden)]
pub mod entry_cache;
pub mod error;
#[doc(hidden)]
pub mod fence;
mod filter;
pub mod fs;
mod iter;
pub mod key;
#[doc(hidden)]
pub mod manifest;
#[doc(hidden)]
pub mod memtable;
#[doc(hidden)]
pub mod page;
#[doc(hidden)]
pub mod pipeline;
#[doc(hidden)]
pub mod range_del;
mod table;
pub mod table2;
pub mod table_cache;
pub mod verify;
#[doc(hidden)]
pub mod wal;

pub use batch::WriteBatch;
pub use db::{Db, DbIter, IterOptions, Options, Snapshot};
pub use error::{Error, Result};
pub use verify::{Problem, ProblemKind, VerifyReport};
#[doc(hidden)]
pub use table::testing;
