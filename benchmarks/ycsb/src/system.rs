//! What the operating system says of this process and of its files.
use std::os::fd::AsRawFd;

/// Processor time of the process so far, in seconds.
pub fn cpu() -> f64 {
    gluon_bench::process::cpu_time_ns() as f64 / 1e9
}
/// The most memory that the system has charged to this process: on macOS its physical footprint.
#[cfg(target_os = "macos")]
pub fn peak_memory() -> u64 {
    gluon_bench::process::peak_phys_footprint_bytes().expect("the footprint")
}
/// The most memory that the system has charged to this process: on Linux the peak of its resident set.
/// Not from `getrusage`, whose value starts at that of the program that started this one.
#[cfg(not(target_os = "macos"))]
pub fn peak_memory() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    let l = s
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .expect("VmHWM");
    let kib: u64 = l
        .trim()
        .trim_end_matches(" kB")
        .parse()
        .expect("a number of kB");
    kib * 1024
}
/// A file as a slice, all of its pages touched.
pub fn mmap<T: Copy>(p: &str) -> &'static [T] {
    let f = std::fs::File::open(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    let l = f.metadata().unwrap().len() as usize;
    // SAFETY: a read-only mapping that is never unmapped, of a file that nobody writes; T is u32 or
    // u64, for which every pattern of bits is a value, and a mapping is aligned to a page.
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            l,
            libc::PROT_READ,
            libc::MAP_SHARED,
            f.as_raw_fd(),
            0,
        );
        assert!(p != libc::MAP_FAILED);
        let b = std::slice::from_raw_parts(p as *const u8, l);
        std::hint::black_box(b.iter().step_by(4096).map(|&x| x as u64).sum::<u64>());
        std::slice::from_raw_parts(p as *const T, l / size_of::<T>())
    }
}
pub fn save<T: Copy>(path: &str, v: &[T]) {
    // SAFETY: u32 or u64 as bytes.
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) };
    std::fs::write(path, b).unwrap();
}
/// Throws a file out of the system's file cache, from which macOS serves even direct reads; returns the
/// bytes that stay.
#[cfg(target_os = "macos")]
pub fn drop_from_cache(path: &str) -> usize {
    let f = std::fs::File::open(path).unwrap();
    let l = f.metadata().unwrap().len() as usize;
    if l == 0 {
        return 0;
    }
    // SAFETY: a shared read-only mapping of the whole file, unmapped before the end; `v` has a byte for
    // each of its pages.
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            l,
            libc::PROT_READ,
            libc::MAP_SHARED,
            f.as_raw_fd(),
            0,
        );
        assert!(p != libc::MAP_FAILED);
        assert!(libc::msync(p, l, libc::MS_INVALIDATE | libc::MS_SYNC) == 0);
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let mut v = vec![0i8; l.div_ceil(page)];
        assert!(libc::mincore(p, l, v.as_mut_ptr()) == 0);
        libc::munmap(p, l);
        v.iter().filter(|&&x| x != 0).count() * page
    }
}
/// Elsewhere a direct read does not look into the cache.
#[cfg(not(target_os = "macos"))]
pub fn drop_from_cache(_: &str) -> usize {
    0
}
