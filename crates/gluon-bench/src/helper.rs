//! CPU use of the RAM disk's `diskimages-helper` over a timed window
//! (macOS; `None` elsewhere or with no `hdiutil` RAM disk). The same
//! method as `tests/raw_read_matrix.rs` (`proc_pid_rusage` deltas).

use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

/// CPU use of one process over an interval, from `proc_pid_rusage`.
#[derive(Clone, Copy, Default, Debug)]
pub struct Ru {
    user_ns: f64,
    sys_ns: f64,
    instr: u64,
    cycles: u64,
}

impl Ru {
    fn since(self, before: Ru) -> Ru {
        Ru {
            user_ns: self.user_ns - before.user_ns,
            sys_ns: self.sys_ns - before.sys_ns,
            instr: self.instr.wrapping_sub(before.instr),
            cycles: self.cycles.wrapping_sub(before.cycles),
        }
    }
}

#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn ns_per_tick() -> f64 {
    let mut tb = libc::mach_timebase_info { numer: 0, denom: 0 };
    // SAFETY: `tb` is a writable `mach_timebase_info`, which the call fills.
    let rc = unsafe { libc::mach_timebase_info(&mut tb) };
    if rc != 0 || tb.denom == 0 {
        return 1.0;
    }
    f64::from(tb.numer) / f64::from(tb.denom)
}

#[cfg(target_os = "macos")]
fn rusage_of(pid: u32) -> Option<Ru> {
    let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: the buffer is a writable `rusage_info_v4`, which is what
    // flavour 4 fills; the cast only changes the pointer's type to the
    // declared `rusage_info_t *`.
    let rc = unsafe {
        libc::proc_pid_rusage(
            pid as libc::c_int,
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return None;
    }
    // SAFETY: initialised by the successful call (and zeroed before).
    let i = unsafe { info.assume_init() };
    let t = ns_per_tick();
    Some(Ru {
        user_ns: i.ri_user_time as f64 * t,
        sys_ns: i.ri_system_time as f64 * t,
        instr: i.ri_instructions,
        cycles: i.ri_cycles,
    })
}

#[cfg(not(target_os = "macos"))]
fn rusage_of(_pid: u32) -> Option<Ru> {
    None
}

/// The pid of the `diskimages-helper` serving the `hdiutil` RAM disk that
/// holds `dir`, if any.
pub fn ram_helper(dir: &Path) -> Option<u32> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let df = Command::new("df").arg(dir).output().ok()?;
    let df = String::from_utf8_lossy(&df.stdout);
    let dev = df.lines().nth(1)?.split_whitespace().next()?.to_string();
    let rest = dev.strip_prefix("/dev/disk")?;
    let n: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let whole = format!("/dev/disk{n}");
    let info = Command::new("hdiutil").arg("info").output().ok()?;
    let info = String::from_utf8_lossy(&info.stdout);
    let mut pid = None;
    for line in info.lines() {
        if let Some(v) = line.strip_prefix("process ID") {
            pid = v.trim_start_matches([' ', ':', '\t']).trim().parse().ok();
        }
        if line.split_whitespace().next() == Some(whole.as_str()) {
            return pid;
        }
        if line.starts_with("=====") {
            pid = None;
        }
    }
    None
}

/// A sample of the helper taken before a window.
pub struct HelperWindow {
    pid: u32,
    before: Ru,
}

impl HelperWindow {
    /// Starts a window on the helper serving `dir`; `None` with no helper.
    pub fn start(dir: &Path) -> Option<HelperWindow> {
        let pid = ram_helper(dir)?;
        Some(HelperWindow {
            pid,
            before: rusage_of(pid)?,
        })
    }

    /// The meta `helper` object: CPU over the window, per read and in cores
    /// of `wall_ns`.
    pub fn finish(self, wall_ns: u64, reads: u64) -> Value {
        let Some(after) = rusage_of(self.pid) else {
            return Value::Null;
        };
        let d = after.since(self.before);
        let rd = reads.max(1) as f64;
        let per = |x: f64| {
            if reads == 0 {
                Value::Null
            } else {
                json!(x / rd)
            }
        };
        json!({
            "pid": self.pid,
            "helper_cores": (d.user_ns + d.sys_ns) / wall_ns.max(1) as f64,
            "helper_user_ns_per_read": per(d.user_ns),
            "helper_sys_ns_per_read": per(d.sys_ns),
            "helper_instr_per_read": per(d.instr as f64),
            "helper_cycles_per_read": per(d.cycles as f64),
        })
    }
}
