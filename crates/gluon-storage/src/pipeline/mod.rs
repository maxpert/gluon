//! The point pipeline: what a cold `get` reads through (the per-thread read
//! scratch, the joined reads of a `multi_get`, the frames of the block cache).

pub(crate) mod point;

pub use point::SPARE_PAGES;
