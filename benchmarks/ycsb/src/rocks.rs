//! The Rust side of `rocks.cc`.
use librocksdb_sys as _; // Links the library.
use std::ffi::{CString, c_char, c_int, c_void};
use std::marker::PhantomData;

/// `RkConfig` of `rocks.cc`.
#[repr(C)]
pub struct Config {
    pub codec: c_int,
    pub interpolate: c_int,
    pub threads: c_int,
    pub memtable: u64,
    pub table: u64,
    pub base: u64,
}
type P = *const u8;
unsafe extern "C" {
    fn rk_open(path: *const c_char, c: *const Config) -> *mut c_void;
    fn rk_close(k: *mut c_void) -> c_int;
    fn rk_put_all(
        k: *mut c_void,
        n: usize,
        keys: *const P,
        key_lens: *const usize,
        vals: *const P,
        lens: *const usize,
    ) -> c_int;
    fn rk_put(k: *mut c_void, key: P, kn: usize, val: P, len: usize) -> c_int;
    fn rk_flush(k: *mut c_void) -> c_int;
    fn rk_wait(k: *mut c_void) -> c_int;
    fn rk_compact(k: *mut c_void) -> c_int;
    fn rk_levels(k: *mut c_void, rows: *mut u64, n: usize) -> usize;
    fn rk_compression(k: *mut c_void, b: *mut u8, n: usize) -> usize;
    fn rk_written() -> u64;
    fn rk_thread_reads(reads: *mut u64, bytes: *mut u64);
    fn rk_reader(k: *mut c_void) -> *mut c_void;
    fn rk_reader_free(r: *mut c_void);
    fn rk_get(r: *mut c_void, key: P, kn: usize, v: *mut P, n: *mut usize) -> c_int;
    fn rk_iter_open(r: *mut c_void, lo: P, n: usize);
    fn rk_iter_step(r: *mut c_void, k: *mut P, kn: *mut usize, v: *mut P, vn: *mut usize) -> c_int;
    fn rk_iter_end(r: *mut c_void);
}

/// Bytes that this process wrote to any file through RocksDB.
pub fn written() -> u64 {
    // SAFETY: reads a counter.
    unsafe { rk_written() }
}
/// Read calls and bytes of this thread so far.
pub fn thread_reads() -> (u64, u64) {
    let (mut a, mut b) = (0, 0);
    // SAFETY: two out parameters.
    unsafe { rk_thread_reads(&mut a, &mut b) };
    (a, b)
}

pub struct Store(*mut c_void);
// SAFETY: a RocksDB DB may be used by any number of threads.
unsafe impl Sync for Store {}
impl Store {
    pub fn open(dir: &str, c: &Config) -> Store {
        let p = CString::new(dir).unwrap();
        // SAFETY: both live through the call.
        let k = unsafe { rk_open(p.as_ptr(), c) };
        assert!(!k.is_null(), "open {dir}");
        Store(k)
    }
    pub fn close(self) {
        // SAFETY: an open store; `self` ends here.
        assert!(unsafe { rk_close(self.0) } == 0);
    }
    /// All rows as one batch.
    pub fn put_all(&self, keys: &[&[u8]], vals: &[&[u8]]) {
        assert!(keys.len() == vals.len());
        let split = |s: &[&[u8]]| -> (Vec<P>, Vec<usize>) {
            s.iter().map(|v| (v.as_ptr(), v.len())).unzip()
        };
        let ((k, kl), (p, l)) = (split(keys), split(vals));
        let (n, k, kl, p, l) = (keys.len(), k.as_ptr(), kl.as_ptr(), p.as_ptr(), l.as_ptr());
        // SAFETY: four arrays of the same length; the library copies the rows.
        assert!(unsafe { rk_put_all(self.0, n, k, kl, p, l) } == 0);
    }
    #[inline]
    pub fn put(&self, k: &[u8], v: &[u8]) {
        // SAFETY: a key and a value with their lengths; the library copies both.
        assert!(unsafe { rk_put(self.0, k.as_ptr(), k.len(), v.as_ptr(), v.len()) } == 0);
    }
    pub fn flush(&self) {
        // SAFETY: an open store.
        assert!(unsafe { rk_flush(self.0) } == 0);
    }
    /// Until no flush and no compaction is waiting or running.
    pub fn wait(&self) {
        // SAFETY: an open store.
        assert!(unsafe { rk_wait(self.0) } == 0);
    }
    pub fn compact(&self) {
        // SAFETY: an open store.
        assert!(unsafe { rk_compact(self.0) } == 0);
    }
    /// Rows of each level that has tables.
    pub fn levels(&self) -> Vec<u64> {
        let mut v = vec![0; 16];
        // SAFETY: the array and its length.
        let n = unsafe { rk_levels(self.0, v.as_mut_ptr(), v.len()) };
        v.truncate(n);
        v
    }
    /// The compression that the properties of the tables name.
    pub fn compression(&self) -> String {
        let mut b = [0u8; 512];
        // SAFETY: the buffer and its length.
        let n = unsafe { rk_compression(self.0, b.as_mut_ptr(), b.len()) };
        String::from_utf8(b[..n].to_vec()).unwrap()
    }
    pub fn reader(&self) -> Reader<'_> {
        // SAFETY: an open store, which outlives the reader.
        Reader(unsafe { rk_reader(self.0) }, PhantomData)
    }
}

/// One thread's read options, pinned value and iterator.
pub struct Reader<'a>(*mut c_void, PhantomData<&'a Store>);
impl Drop for Reader<'_> {
    fn drop(&mut self) {
        // SAFETY: made by `rk_reader`, freed once.
        unsafe { rk_reader_free(self.0) }
    }
}
impl Reader<'_> {
    /// The value, pinned until the next call.
    #[inline]
    pub fn get(&mut self, k: &[u8]) -> Option<&[u8]> {
        let (mut p, mut n) = (std::ptr::null(), 0);
        // SAFETY: on 1 the slice is valid until the reader's next call, which needs `&mut`.
        unsafe {
            match rk_get(self.0, k.as_ptr(), k.len(), &mut p, &mut n) {
                1 => Some(std::slice::from_raw_parts(p, n)),
                0 => None,
                _ => panic!("get"),
            }
        }
    }
    /// At most `limit` rows from `lo` on, one step for each row and, as in the RocksDB binding of
    /// YCSB, one more after the last; the slices are valid during the call.
    #[inline]
    pub fn scan(&mut self, lo: &[u8], limit: usize, f: &mut impl FnMut(&[u8], &[u8])) {
        // SAFETY: `lo` outlives the iterator, which ends below; key and value stay until the next step.
        unsafe {
            rk_iter_open(self.0, lo.as_ptr(), lo.len());
            for i in 0..=limit {
                let (mut k, mut kn, mut v, mut vn) = (std::ptr::null(), 0, std::ptr::null(), 0);
                match rk_iter_step(self.0, &mut k, &mut kn, &mut v, &mut vn) {
                    1 if i == limit => {}
                    1 => f(
                        std::slice::from_raw_parts(k, kn),
                        std::slice::from_raw_parts(v, vn),
                    ),
                    0 => break,
                    _ => panic!("range"),
                }
            }
            rk_iter_end(self.0);
        }
    }
}
