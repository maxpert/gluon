//! Process metrics: peak resident set, macOS physical footprint, CPU time.

/// Peak resident set size of this process in bytes (`getrusage`
/// `ru_maxrss`, normalised to bytes on every platform).
pub fn peak_rss_bytes() -> u64 {
    todo!("slice 007: getrusage")
}

/// The lifetime peak physical footprint in bytes from `proc_pid_rusage`
/// (`ri_lifetime_max_phys_footprint`, or `ri_phys_footprint` where that is
/// all there is) on macOS; `None` where unavailable.
pub fn peak_phys_footprint_bytes() -> Option<u64> {
    todo!("slice 007: proc_pid_rusage")
}

/// User plus system CPU time of this process so far, in nanoseconds.
pub fn cpu_time_ns() -> u64 {
    todo!("slice 007: getrusage")
}
