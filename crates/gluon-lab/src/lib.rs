//! Performance spikes for `the design notes`.
//!
//! The code here is correct, as differential tests against an oracle show,
//! but it is not durable. It may be thrown away. Code that proves itself
//! moves into `gluon-storage` through the normal slice process.

pub mod groups;
pub mod ingest;
pub mod page;
