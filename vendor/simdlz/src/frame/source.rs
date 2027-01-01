use std::io::{self, ErrorKind};
use std::sync::Arc;

use crate::Error;

/// Bytes that can be read at any position, by many threads at the same time: what a
/// [`Seekable`](super::Seekable) reads from.
///
/// It is there for bytes in memory (`&[u8]`, `Vec<u8>`), for [`File`](std::fs::File) on Unix and
/// Windows, and for references, `Box`es and `Arc`s of all of them. Implement it for other sources, such as an
/// object store.
///
/// **The bytes must not change while a [`Seekable`](super::Seekable) is open.** If a file changes, reading
/// can give an error, but it can also give the new content, or old and new content mixed, without an
/// error. Checks in the frame do not prevent that. To replace a file, write a new one and rename it.
///
/// On Windows, reading moves the position of the `File` that [`Read`](std::io::Read) and
/// [`Seek`](std::io::Seek) use, because the system has no call that leaves it alone. A
/// [`Seekable`](super::Seekable) does not use that position. If other code reads the same file with
/// `Read`, open the file once more for that. Windows also does the reads of one `File` one after another,
/// so threads that share it wait for each other there. To avoid that, open the file once for each thread.
///
/// ```
/// use std::io;
/// use simdlz::frame::ReadAt;
///
/// /// A part of another source.
/// struct Part<S> {
///     source: S,
///     start: u64,
///     len: u64,
/// }
///
/// impl<S: ReadAt> ReadAt for Part<S> {
///     fn size(&self) -> io::Result<u64> {
///         Ok(self.len)
///     }
///     fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
///         let left = self.len.saturating_sub(offset).min(buf.len() as u64) as usize;
///         self.source.read_at(&mut buf[..left], self.start + offset)
///     }
/// }
/// ```
pub trait ReadAt {
    /// Returns the number of bytes.
    fn size(&self) -> io::Result<u64>;
    /// Reads bytes from `offset` on to the start of `buf`, and returns how many. They may be fewer than
    /// `buf` has room for. 0 means that there are none at `offset`.
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize>;
    /// Returns all bytes, if they are in memory. Then they are used where they are, and
    /// [`ReadAt::read_at`] is not called. The default is `None`.
    fn bytes(&self) -> Option<&[u8]> {
        None
    }
}

impl ReadAt for [u8] {
    fn size(&self) -> io::Result<u64> {
        Ok(self.len() as u64)
    }
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        let from = usize::try_from(offset).unwrap_or(usize::MAX);
        let there = self.get(from..).unwrap_or(&[]);
        let n = there.len().min(buf.len());
        buf[..n].copy_from_slice(&there[..n]);
        Ok(n)
    }
    #[inline(always)]
    fn bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl ReadAt for Vec<u8> {
    fn size(&self) -> io::Result<u64> {
        self[..].size()
    }
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        self[..].read_at(buf, offset)
    }
    #[inline(always)]
    fn bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

#[cfg(any(unix, windows))]
impl ReadAt for std::fs::File {
    fn size(&self) -> io::Result<u64> {
        Ok(self.metadata()?.len())
    }
    #[cfg(unix)]
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        std::os::unix::fs::FileExt::read_at(self, buf, offset)
    }
    #[cfg(windows)]
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        std::os::windows::fs::FileExt::seek_read(self, buf, offset)
    }
}

macro_rules! forward {
    ($pointer:ty) => {
        impl<T: ReadAt + ?Sized> ReadAt for $pointer {
            fn size(&self) -> io::Result<u64> {
                (**self).size()
            }
            fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
                (**self).read_at(buf, offset)
            }
            #[inline(always)]
            fn bytes(&self) -> Option<&[u8]> {
                (**self).bytes()
            }
        }
    };
}
forward!(&T);
forward!(Box<T>);
forward!(Arc<T>);

/// Fills `buf` with at least `least` bytes from `at` on. Returns how many there are.
fn fill<S: ReadAt>(src: &S, buf: &mut [u8], least: usize, at: u64) -> io::Result<usize> {
    let mut got = 0;
    while got < least {
        match src.read_at(&mut buf[got..], at + got as u64) {
            Ok(0) => return Err(Error::Truncated.into()),
            Ok(n) if n > buf.len() - got => {
                let e = "a source has read more than it was asked for";
                return Err(io::Error::new(ErrorKind::InvalidData, e));
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

/// The part of a source that was read last, if the source is not in memory.
#[derive(Default)]
pub(super) struct Window {
    mem: Vec<u8>,
    /// Where the part starts in the source, and its length. The rest of `mem` means nothing.
    at: u64,
    len: usize,
}

impl Window {
    /// The least that is allocated.
    pub(super) const LEAST: usize = 32 * 1024;

    pub(super) fn capacity(&self) -> usize {
        self.mem.capacity()
    }
    /// The `n` bytes at `at`, which must end at `end` or before it. If they have to be read, this reads
    /// more with them: up to `ahead` bytes in all, but not past `end`.
    #[inline]
    pub(super) fn get<'a, S: ReadAt>(
        &'a mut self,
        src: &'a S,
        at: u64,
        n: usize,
        end: u64,
        ahead: usize,
    ) -> io::Result<&'a [u8]> {
        if at > end || n as u64 > end - at {
            return Err(Error::Corrupt.into());
        }
        if let Some(b) = src.bytes() {
            let from = usize::try_from(at).ok();
            let b = from.and_then(|from| b.get(from..)?.get(..n));
            return b.ok_or_else(|| Error::Truncated.into());
        }
        if !self.has(at, n) {
            let most = (end - at).min(ahead.max(n) as u64) as usize;
            self.read(src, at, n, most)?;
        }
        let from = (at - self.at) as usize;
        Ok(&self.mem[from..from + n])
    }
    /// The `n` bytes before `end`. If they have to be read, this reads some before them too.
    pub(super) fn before<'a, S: ReadAt>(
        &'a mut self,
        src: &'a S,
        end: u64,
        n: usize,
    ) -> io::Result<&'a [u8]> {
        let at = end.checked_sub(n as u64).ok_or(Error::Corrupt)?;
        if src.bytes().is_none() && !self.has(at, n) {
            let all = end.min(n.max(Window::LEAST) as u64) as usize;
            self.read(src, end - all as u64, all, all)?;
        }
        self.get(src, at, n, end, n)
    }
    /// The `dst.len()` bytes at `at`. This keeps the part that was read last.
    pub(super) fn copy<S: ReadAt>(&self, src: &S, at: u64, dst: &mut [u8]) -> io::Result<()> {
        let n = dst.len();
        if let Some(b) = src.bytes() {
            let from = usize::try_from(at).ok();
            let b = from.and_then(|from| b.get(from..)?.get(..n));
            dst.copy_from_slice(b.ok_or(Error::Truncated)?);
            return Ok(());
        }
        if self.has(at, n) {
            dst.copy_from_slice(&self.mem[(at - self.at) as usize..][..n]);
            return Ok(());
        }
        fill(src, dst, n, at).map(|_| ())
    }
    fn has(&self, at: u64, n: usize) -> bool {
        at >= self.at && at - self.at <= self.len as u64 && n <= self.len - (at - self.at) as usize
    }
    /// Reads at least `n` and up to `most` bytes at `at`.
    fn read<S: ReadAt>(&mut self, src: &S, at: u64, n: usize, most: usize) -> io::Result<()> {
        // What is there already is not read again.
        let there = if self.has(at, 0) {
            let from = (at - self.at) as usize;
            self.mem.copy_within(from..self.len, 0);
            self.len - from
        } else {
            0
        };
        if self.mem.len() < most {
            // Never the old memory and the new one at once. A few bytes are read again instead.
            self.len = 0;
            self.mem = Vec::new();
            self.mem = vec![0; most.max(Window::LEAST)];
            return self.read(src, at, n, most);
        }
        // If this fails, what is there is still right.
        (self.at, self.len) = (at, there);
        if n > there {
            self.len += fill(
                src,
                &mut self.mem[there..most],
                n - there,
                at + there as u64,
            )?;
        }
        Ok(())
    }
}
