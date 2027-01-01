//! Memory for the bytes that a stream has to keep between two calls.

/// The most bytes that wait when the memory grows. As many are moved to the front of it.
const FEW: usize = 32;

/// Bytes that wait, in memory that is kept and only grows. Each byte of it is initialised at most once.
pub(super) struct Buffer {
    /// Its length is how much is initialised.
    mem: Vec<u8>,
    /// The bytes that wait are `mem[at..end]`.
    at: usize,
    end: usize,
}

impl Buffer {
    /// Allocates nothing.
    pub(super) fn new() -> Buffer {
        Buffer {
            mem: Vec::new(),
            at: 0,
            end: 0,
        }
    }
    pub(super) fn bytes(&self) -> &[u8] {
        &self.mem[self.at..self.end]
    }
    pub(super) fn len(&self) -> usize {
        self.end - self.at
    }
    pub(super) fn is_empty(&self) -> bool {
        self.at == self.end
    }
    pub(super) fn capacity(&self) -> usize {
        self.mem.capacity()
    }
    /// Makes room for `total` bytes, with the ones that wait. For `most`, see [`Buffer::move_or_grow`].
    #[inline]
    fn reserve(&mut self, total: usize, most: usize) {
        // Few bytes move to the front, also if there is room behind them. So the same memory is used
        // again and again, and is in the cache, instead of all of `mem`, one block after the other. But
        // they stay if they are almost there, as behind the header of a frame.
        if self.mem.len() - self.at < total || (self.at >= FEW && self.len() <= FEW) {
            self.move_or_grow(total, most);
        }
    }
    /// Moves what waits to the front. If the memory has to grow, its size at least doubles, but not past
    /// `most`, unless `total` is more.
    #[inline(never)]
    fn move_or_grow(&mut self, total: usize, most: usize) {
        let len = self.len();
        if self.mem.capacity() >= total {
            self.mem.copy_within(self.at..self.end, 0);
            if self.mem.len() < total {
                self.mem.resize(total, 0);
            }
        } else {
            let size = (2 * self.mem.capacity()).min(most).max(total);
            // The old memory is freed first: never both at once. What waits then is a header or the
            // head of a record, because after that the length of the whole is known.
            let mut few = [0; FEW];
            if let Some(few) = few.get_mut(..len) {
                few.copy_from_slice(self.bytes());
                self.mem = Vec::new();
                self.mem = vec![0; size];
                self.mem[..len].copy_from_slice(few);
            } else {
                debug_assert!(false, "{len} bytes wait and the memory grows");
                self.mem.copy_within(self.at..self.end, 0);
                self.mem.resize(size, 0);
            }
        }
        (self.at, self.end) = (0, len);
    }
    /// The memory for `total` bytes, empty, if none wait. The caller appends no more than that, and then
    /// calls [`Buffer::appended`]. Nothing is initialised first.
    pub(super) fn append(&mut self, total: usize, most: usize) -> &mut Vec<u8> {
        debug_assert!(self.is_empty());
        self.clear();
        self.mem.clear();
        if self.mem.capacity() < total {
            let size = (2 * self.mem.capacity()).min(most).max(total);
            // The old memory is freed first.
            self.mem = Vec::new();
            self.mem = Vec::with_capacity(size);
        }
        &mut self.mem
    }
    /// What was appended to [`Buffer::append`] waits now.
    pub(super) fn appended(&mut self) {
        self.end = self.mem.len();
    }
    /// The `n` bytes behind the ones that wait. Their values are unspecified. For `most`, see
    /// [`Buffer::move_or_grow`].
    pub(super) fn room(&mut self, n: usize, most: usize) -> &mut [u8] {
        self.reserve(self.len() + n, most);
        &mut self.mem[self.end..][..n]
    }
    /// Adds the first `n` bytes of the last [`Buffer::room`] to the ones that wait.
    pub(super) fn add(&mut self, n: usize) {
        self.end += n;
    }
    /// Adds `b` to the bytes that wait, with room for `total`.
    pub(super) fn push(&mut self, b: &[u8], total: usize, most: usize) {
        self.reserve(total, most);
        self.room(b.len(), most).copy_from_slice(b);
        self.add(b.len());
    }
    /// Drops the first `n` bytes that wait.
    pub(super) fn take(&mut self, n: usize) {
        self.at += n;
        if self.at == self.end {
            self.clear();
        }
    }
    /// Moves as many bytes as fit to the start of `to`, and returns how many.
    pub(super) fn give(&mut self, to: &mut [u8]) -> usize {
        let n = self.len().min(to.len());
        to[..n].copy_from_slice(&self.bytes()[..n]);
        self.take(n);
        n
    }
    pub(super) fn clear(&mut self) {
        (self.at, self.end) = (0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grows_in_steps_and_keeps_what_waits() {
        let mut b = Buffer::new();
        b.push(&[1; 50], 100, 1000);
        assert_eq!(b.mem.len(), 100);
        b.push(&[1; 50], 100, 1000);
        b.take(98);
        // Moved to the front: there is room.
        b.push(&[2; 8], 100, 1000);
        assert_eq!((b.mem.len(), b.at, b.end), (100, 0, 10));
        b.push(&[3], 101, 1000);
        assert_eq!(b.mem.len(), 200);
        b.push(&[3], 201, 350);
        assert_eq!(b.mem.len(), 350);
        b.push(&[3; 388], 400, 350);
        assert_eq!(b.mem.len(), 400);
        let want = [&[1; 2][..], &[2; 8], &[3; 390]].concat();
        let mut out = [0; 1000];
        assert_eq!(b.give(&mut out[..7]), 7);
        assert_eq!(b.give(&mut out[7..]), 393);
        assert_eq!(out[..400], want);
        assert!(b.is_empty());
    }

    #[test]
    fn appended_bytes_wait_and_nothing_else_is_initialised() {
        let mut b = Buffer::new();
        b.append(3000, 9000).extend_from_slice(&[7; 40]);
        b.appended();
        assert_eq!((b.mem.len(), b.capacity()), (40, 3000));
        b.take(30);
        // More room than was written so far, in the same memory.
        b.push(&[8; 100], 110, 9000);
        assert_eq!(b.bytes(), [&[7; 10][..], &[8; 100]].concat());
        assert_eq!((b.mem.len(), b.capacity()), (110, 3000));
        b.clear();
        assert_eq!(b.append(3000, 9000).len(), 0);
        b.appended();
        assert!(b.is_empty());
    }

    #[test]
    fn what_waits_behind_a_header_stays_if_there_is_room() {
        let mut b = Buffer::new();
        b.push(&[1; 900], 900, 1000);
        b.clear();
        b.push(&[2; 11], 11, 1000);
        b.take(8);
        b.push(&[3; 500], 503, 1000);
        assert_eq!((b.at, b.end), (8, 511));
        b.clear();
        // Without room behind it, it moves. The memory does not grow for that.
        b.push(&[2; 11], 11, 1000);
        b.take(8);
        b.push(&[3; 890], 893, 1000);
        assert_eq!((b.at, b.end, b.capacity()), (0, 893, 900));
        assert_eq!(b.bytes(), [&[2; 3][..], &[3; 890]].concat());
    }

    #[test]
    fn few_bytes_that_wait_move_to_the_front() {
        let mut b = Buffer::new();
        b.push(&[1; 44], 1000, 1000);
        for k in 0..5 {
            b.take(40);
            b.room(40, 1000).fill(k);
            assert_eq!((b.at, b.end), (0, 4));
            b.add(40);
        }
        // More than a few stay where they are, as long as there is room.
        b.take(4);
        b.room(40, 1000);
        assert_eq!((b.at, b.end), (4, 44));
        assert_eq!(b.bytes(), [4; 40]);
    }
}
