//! [`RangeBuf`], the reusable result of a range read.

use crate::error::Result;
use crate::iter::{Rows, Val};

/// The rows of one range read, all in one buffer.
///
/// [`Db::scan_into`] fills it. Use the same `RangeBuf` for many reads: each one
/// replaces the rows and keeps the memory, so a read that is no larger than an
/// earlier one needs no new memory for its rows.
///
/// The buffer only grows. It has room for the largest range it held, and that
/// memory belongs to the caller: [`Options::memory_budget`] does not count it.
/// Drop the buffer to free it.
///
/// ```
/// use std::{path::Path, sync::Arc};
/// use gluon_storage::{Db, Options, RangeBuf, fs::SimFs};
///
/// # fn main() -> gluon_storage::Result<()> {
/// let db = Db::open(Arc::new(SimFs::new()), Path::new("/db"), Options::default())?;
/// db.put(b"a", b"1")?;
/// db.put(b"b", b"2")?;
/// db.put(b"c", b"3")?;
///
/// let mut rows = RangeBuf::new();
/// db.scan_into(b"a", Some(b"c"), 100, &mut rows)?;
/// assert_eq!(rows.len(), 2);
/// for (key, value) in rows.iter() {
///     println!("{key:?} = {value:?}");
/// }
///
/// // The next read uses the same memory.
/// db.scan_into(b"c", None, 100, &mut rows)?;
/// assert_eq!(rows.get(0), Some((&b"c"[..], &b"3"[..])));
/// # db.close()
/// # }
/// ```
///
/// [`Db::scan_into`]: crate::Db::scan_into
/// [`Options::memory_budget`]: crate::Options::memory_budget
#[derive(Default, Clone)]
pub struct RangeBuf {
    /// Each row's key, then its value, row after row, but for `starts`.
    bytes: Vec<u8>,
    /// Where each row's key and value end in `bytes`.
    ends: Vec<(usize, usize)>,
    /// Where the key and the value of the first rows start, up to the last row
    /// of which they do not lie one after the other. A row past them starts where
    /// the one before it ends. Empty unless a table was read.
    starts: Vec<(usize, usize)>,
}

impl RangeBuf {
    /// An empty buffer. It allocates nothing until it is filled.
    pub fn new() -> RangeBuf {
        RangeBuf::default()
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Row `i` as `(key, value)`, in key order; `None` past the last row.
    #[inline]
    pub fn get(&self, i: usize) -> Option<(&[u8], &[u8])> {
        let &(key, value) = self.ends.get(i)?;
        let (k, v) = self.start(i)?;
        Some((self.bytes.get(k..key)?, self.bytes.get(v..value)?))
    }

    /// Where the key and the value of row `i` start.
    #[inline]
    fn start(&self, i: usize) -> Option<(usize, usize)> {
        if let Some(&s) = self.starts.get(i) {
            return Some(s);
        }
        let start = match i.checked_sub(1) {
            Some(before) => self.ends.get(before)?.1,
            None => 0,
        };
        Some((start, self.ends.get(i)?.0))
    }

    /// The rows as `(key, value)`, in key order.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&[u8], &[u8])> + ExactSizeIterator {
        (0..self.len()).map(|i| self.get(i).unwrap_or_default())
    }

    /// Removes the rows and keeps the memory.
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.ends.clear();
        self.starts.clear();
    }

    /// The memory the buffer holds, in bytes, used or not.
    pub fn memory_bytes(&self) -> usize {
        self.bytes.capacity()
            + (self.ends.capacity() + self.starts.capacity()) * size_of::<(usize, usize)>()
    }
}

impl std::fmt::Debug for RangeBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RangeBuf")
            .field("rows", &self.len())
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

impl Rows for RangeBuf {
    #[inline]
    fn count(&self) -> usize {
        self.ends.len()
    }

    #[inline]
    fn last_is(&self, key: &[u8]) -> bool {
        self.len()
            .checked_sub(1)
            .and_then(|i| self.get(i))
            .is_some_and(|(k, _)| k == key)
    }

    #[inline]
    fn key(&mut self, key: &[u8]) {
        self.bytes.extend_from_slice(key);
        self.ends.push((self.bytes.len(), self.bytes.len()));
    }

    #[inline]
    fn value(&mut self, v: Val<'_>) -> Result<()> {
        match v {
            Val::Bytes(b) => self.bytes.extend_from_slice(b),
            Val::End(at) => at.append_to(&mut self.bytes)?,
        }
        self.end_value();
        Ok(())
    }

    #[inline]
    fn whole_blocks(&mut self) -> Option<&mut RangeBuf> {
        Some(self)
    }
}

/// For rows whose values are unpacked together: their keys lie in front of them.
/// Every other row starts where the one before it ends, so the last row added so
/// must end where the bytes end.
impl RangeBuf {
    /// The bytes, to append to.
    #[inline]
    pub(crate) fn bytes(&mut self) -> &mut Vec<u8> {
        &mut self.bytes
    }

    /// Adds a row whose key is the bytes from `key` to the end, and whose value
    /// is, or will be, `value`.
    #[inline]
    pub(crate) fn row_at(&mut self, key: usize, value: std::ops::Range<usize>) {
        while self.starts.len() < self.ends.len() {
            match self.start(self.starts.len()) {
                Some(s) => self.starts.push(s),
                None => break,
            }
        }
        self.starts.push((key, value.start));
        self.ends.push((self.bytes.len(), value.end));
    }

    /// The last row's value ends here.
    #[inline]
    pub(crate) fn end_value(&mut self) {
        if let Some(e) = self.ends.last_mut() {
            e.1 = self.bytes.len();
        }
    }
}
