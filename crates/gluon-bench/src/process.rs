//! Process metrics: peak resident set, macOS physical footprint, CPU time,
//! and the resident set and thread count now (macOS: `proc_pid_rusage` and
//! `proc_pidinfo`; Linux: `/proc/self/status`, read with no `unsafe`).
//! Slice TST-4 adds the open descriptors and the free disk space.
//!
//! These are the only `unsafe` blocks of the crate: `getrusage`,
//! `proc_pid_rusage` and `statvfs` have no safe wrapper in `std`, and the
//! slices ask for exactly those calls. Each block is a plain FFI call that fills a struct
//! we own.

use std::mem::MaybeUninit;

fn rusage_self() -> Option<libc::rusage> {
    let mut ru = MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `ru` is a valid, writable `rusage`; `getrusage` fills it
    // completely when it returns 0, and we read it only then.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc == 0 {
        // SAFETY: initialised by the successful call (and zeroed before).
        Some(unsafe { ru.assume_init() })
    } else {
        None
    }
}

/// Peak resident set size of this process in bytes (`getrusage`
/// `ru_maxrss`, normalised to bytes on every platform).
pub fn peak_rss_bytes() -> u64 {
    let Some(ru) = rusage_self() else { return 0 };
    let raw = u64::try_from(ru.ru_maxrss).unwrap_or(0);
    // macOS reports bytes; Linux and the BSDs report KiB.
    if cfg!(target_os = "macos") {
        raw
    } else {
        raw.saturating_mul(1024)
    }
}

/// The lifetime peak physical footprint in bytes from `proc_pid_rusage`
/// (`ri_lifetime_max_phys_footprint`, or `ri_phys_footprint` where that is
/// all there is) on macOS; `None` where unavailable.
#[cfg(target_os = "macos")]
pub fn peak_phys_footprint_bytes() -> Option<u64> {
    /// `RUSAGE_INFO_V4`, the first flavour with the lifetime maximum.
    const RUSAGE_INFO_V4: libc::c_int = 4;
    let mut info = MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: the buffer is a writable `rusage_info_v4`, which is what
    // flavour 4 fills; the cast only changes the pointer's type to the
    // declared `rusage_info_t *`.
    let rc = unsafe {
        libc::proc_pid_rusage(
            std::process::id() as libc::c_int,
            RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return None;
    }
    // SAFETY: initialised by the successful call (and zeroed before).
    let info = unsafe { info.assume_init() };
    let peak = info
        .ri_lifetime_max_phys_footprint
        .max(info.ri_phys_footprint);
    Some(peak)
}

/// The resident set size of this process now, in bytes (not the peak):
/// `ri_resident_size` from `proc_pid_rusage` on macOS; `None` elsewhere.
/// Slice 013 samples it around `open`, to see what each engine holds
/// before any read (index and filter blocks, caches, buffers).
#[cfg(target_os = "macos")]
pub fn resident_bytes() -> Option<u64> {
    const RUSAGE_INFO_V4: libc::c_int = 4;
    let mut info = MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: as in `peak_phys_footprint_bytes`: a writable
    // `rusage_info_v4` for flavour 4, the cast only retypes the pointer.
    let rc = unsafe {
        libc::proc_pid_rusage(
            std::process::id() as libc::c_int,
            RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return None;
    }
    // SAFETY: initialised by the successful call (and zeroed before).
    let info = unsafe { info.assume_init() };
    Some(info.ri_resident_size)
}

/// The number of threads of this process now (`pti_threadnum` from
/// `proc_pidinfo(PROC_PIDTASKINFO)`) on macOS; `None` elsewhere. Slice 013
/// records it for every run, RocksDB's background threads included.
#[cfg(target_os = "macos")]
pub fn thread_count() -> Option<u64> {
    let mut info = MaybeUninit::<libc::proc_taskinfo>::zeroed();
    let size = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
    // SAFETY: `info` is a writable `proc_taskinfo` of `size` bytes, which is
    // what flavour `PROC_PIDTASKINFO` fills; the call writes at most `size`
    // bytes and returns how many it wrote.
    let n = unsafe {
        libc::proc_pidinfo(
            std::process::id() as libc::c_int,
            libc::PROC_PIDTASKINFO,
            0,
            info.as_mut_ptr().cast(),
            size,
        )
    };
    if n != size {
        return None;
    }
    // SAFETY: fully written by the successful call (and zeroed before).
    let info = unsafe { info.assume_init() };
    u64::try_from(info.pti_threadnum).ok()
}

/// The value of the field `key` in the text of `/proc/<pid>/status`: the
/// first whitespace-separated token after `key:` on its line, as a `u64`,
/// times 1024 if the line's unit is `kB`. `None` if the field is missing or
/// does not parse.
#[cfg(any(target_os = "linux", test))]
fn proc_status_field(status: &str, key: &str) -> Option<u64> {
    let rest = status
        .lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))?;
    let mut words = rest.split_whitespace();
    let n: u64 = words.next()?.parse().ok()?;
    match words.next() {
        None => Some(n),
        Some("kB") => n.checked_mul(1024),
        Some(_) => None,
    }
}

/// A field of `/proc/self/status` (see [`proc_status_field`]).
#[cfg(target_os = "linux")]
fn proc_self_status(key: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    proc_status_field(&status, key)
}

/// The number of threads of this process now: `Threads` from
/// `/proc/self/status` on Linux.
#[cfg(target_os = "linux")]
pub fn thread_count() -> Option<u64> {
    proc_self_status("Threads")
}

/// The resident set size now, in bytes: `VmRSS` from `/proc/self/status`
/// on Linux.
#[cfg(target_os = "linux")]
pub fn resident_bytes() -> Option<u64> {
    proc_self_status("VmRSS")
}

/// The thread count now; only macOS and Linux are wired up.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn thread_count() -> Option<u64> {
    None
}

/// The resident set size now; only macOS and Linux are wired up.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn resident_bytes() -> Option<u64> {
    None
}

/// The lifetime peak physical footprint; only macOS has one. (Linux's
/// peak resident set, `VmHWM`, is what [`peak_rss_bytes`] already reports
/// through `getrusage`.)
#[cfg(not(target_os = "macos"))]
pub fn peak_phys_footprint_bytes() -> Option<u64> {
    None
}

/// User plus system CPU time of this process so far, in nanoseconds.
pub fn cpu_time_ns() -> u64 {
    let Some(ru) = rusage_self() else { return 0 };
    let tv = |t: libc::timeval| {
        u64::try_from(t.tv_sec)
            .unwrap_or(0)
            .saturating_mul(1_000_000_000)
            .saturating_add(u64::try_from(t.tv_usec).unwrap_or(0).saturating_mul(1000))
    };
    tv(ru.ru_utime).saturating_add(tv(ru.ru_stime))
}

/// The 1, 5 and 15 minute load averages of the machine (`getloadavg`), or
/// `None` if the system does not report them. Recorded with each run, so a
/// busy machine shows in the data (review 1, L5).
pub fn load_average() -> Option<[f64; 3]> {
    let mut la = [0f64; 3];
    // SAFETY: `la` is a writable array of three doubles, which is the most
    // `getloadavg` writes when asked for three samples.
    let n = unsafe { libc::getloadavg(la.as_mut_ptr(), 3) };
    (n == 3).then_some(la)
}

/// The file descriptors this process has open now, from `/dev/fd` (Linux:
/// `/proc/self/fd`), without the one that reads the directory; `None` where
/// there is no such directory.
pub fn open_fds() -> Option<u64> {
    let dir = if cfg!(target_os = "linux") {
        "/proc/self/fd"
    } else {
        "/dev/fd"
    };
    let n = std::fs::read_dir(dir).ok()?.count() as u64;
    Some(n.saturating_sub(1))
}

/// The bytes a user may still write to the file system of `path`
/// (`statvfs`), or `None` if the system does not say.
pub fn free_disk_bytes(path: &std::path::Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut st = MaybeUninit::<libc::statvfs>::zeroed();
    // SAFETY: `path` is a NUL-terminated string that outlives the call, and
    // `st` a writable `statvfs`, which the call fills when it returns 0.
    let rc = unsafe { libc::statvfs(path.as_ptr(), st.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: initialised by the successful call (and zeroed before).
    let st = unsafe { st.assume_init() };
    #[allow(clippy::unnecessary_cast)] // The fields' types differ by system.
    let (blocks, size) = (st.f_bavail as u64, st.f_frsize as u64);
    blocks.checked_mul(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn descriptors_and_free_space_are_reported() {
        // Other tests of this process open files too, so only a count far
        // above theirs is telling.
        let before = open_fds().expect("descriptors");
        let held: Vec<_> = (0..100)
            .map(|_| std::fs::File::open("/dev/null").expect("open"))
            .collect();
        let now = open_fds().expect("descriptors");
        assert!(
            now >= before + 90,
            "{before} then {now} with {}",
            held.len()
        );
        let free = free_disk_bytes(&std::env::temp_dir()).expect("free space");
        assert!(free > 0);
    }

    const STATUS: &str = "Name:\tgluon-bench\nUmask:\t0022\nVmPeak:\t  123456 kB\n\
        VmHWM:\t    9000 kB\nVmRSS:\t    8192 kB\nThreads:\t7\nSigQ:\t0/63711\n";

    #[test]
    fn proc_status_fields_parse_in_bytes_and_counts() {
        assert_eq!(proc_status_field(STATUS, "VmRSS"), Some(8192 * 1024));
        assert_eq!(proc_status_field(STATUS, "VmHWM"), Some(9000 * 1024));
        assert_eq!(proc_status_field(STATUS, "Threads"), Some(7));
        // A key is matched whole, up to its colon.
        assert_eq!(proc_status_field(STATUS, "Vm"), None);
        assert_eq!(proc_status_field(STATUS, "Missing"), None);
        // Malformed values are `None`, never a panic.
        assert_eq!(proc_status_field("Threads:\n", "Threads"), None);
        assert_eq!(proc_status_field("Threads:\tmany\n", "Threads"), None);
        assert_eq!(proc_status_field("VmRSS:\t1 MB\n", "VmRSS"), None);
        let huge = format!("VmRSS:\t{} kB\n", u64::MAX);
        assert_eq!(proc_status_field(&huge, "VmRSS"), None);
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn resident_set_and_threads_are_reported() {
        let rss = resident_bytes().expect("resident set");
        assert!(rss > 0 && rss < 1 << 40, "resident {rss}");
        let threads = thread_count().expect("thread count");
        assert!(threads >= 1);
    }
}
