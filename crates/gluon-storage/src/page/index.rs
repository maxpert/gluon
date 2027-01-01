//! The rules of the index pages of a table.
//!
//! Entry *i* of an index page is the last user key of one child, with that
//! child's last sequence number; entries order by `(separator ascending, last
//! seq descending)`.
//!
//! - Every entry's kind code is 0, and the header flags that other kinds would
//!   set are clear.
//! - At level 0 every value has at most 5 bytes; the table's reader checks that
//!   each one has exactly 5, and what they say.
//! - Above level 0 every value is empty (`vheap_len = 0`).
//!
//! **`SAME_KEY` is level-wide**: it is set exactly when the entry's separator
//! equals the previous separator of the same level, so two children whose last
//! entries share a user key give equal separators with descending seqs.
//! `CONT_PREV` and `CONT_NEXT` link consecutive pages of one level the same way.
//!
//! **Children.** `ilevel` is the page's level and `aux` the logical page of its
//! first child. At level 0 the children are frames, whose pages the values
//! count. Child *i* of a page at level *k* > 0 is the index page at `aux + i`,
//! which has `ilevel = k − 1`. Consecutive pages of a level tile the level below.
//!
//! **Page cuts.** An index page closes before an entry when the derived layout
//! with it would pass `0xFE8` (rule 1), when `n` would pass 256 (rule 2), or by
//! the tie rule (rule 3): the page has 16 entries or more, the entry would make
//! the common prefix more than 4 bytes shorter, and the page is at least 75%
//! full, by its bytes or by its entries. Levels are built until one has a single
//! page, the root; `index_levels ≥ 1`.

/// `page_type` of an index page in the trailer.
pub const PAGE_TYPE_INDEX: u8 = 2;

/// The header's kind byte of an index page.
pub(crate) const KIND_INDEX_PAGE: u8 = 1;
