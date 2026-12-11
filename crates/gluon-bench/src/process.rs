//! Process metrics: peak resident set, macOS physical footprint, CPU time.
//!
//! These are the only `unsafe` blocks of the crate: `getrusage` and
//! `proc_pid_rusage` have no safe wrapper in `std`, and the slice asks for
//! exactly those calls. Each block is a plain FFI call that fills a struct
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

/// The thread count now; only macOS is wired up.
#[cfg(not(target_os = "macos"))]
pub fn thread_count() -> Option<u64> {
    None
}

/// The resident set size now; only macOS is wired up.
#[cfg(not(target_os = "macos"))]
pub fn resident_bytes() -> Option<u64> {
    None
}

/// The lifetime peak physical footprint; only macOS has one.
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
