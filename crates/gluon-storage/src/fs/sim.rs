//! An in-memory file system that models power loss.
//!
//! Model, chosen to be at least as harsh as ext4/XFS on Linux and APFS:
//!
//! - **File data.** Bytes appended since the file's last `sync` are pending.
//!   At a power loss each pending append independently survives whole, is
//!   lost, or is torn: a random subset of its 512-byte sectors persists. A
//!   later append can survive while an earlier one is lost; the gap reads as
//!   zeros. Synced bytes always survive.
//! - **Directory entries.** Creates, renames and removes are pending until
//!   their directory is synced. At a power loss each directory keeps a random
//!   prefix of its pending operations (a metadata journal commits in order).
//!   A file whose entry is not durable is gone, even if its data was synced.
//! - **Process crash** ([`CrashKind::Process`]) loses nothing that reached the
//!   file system: every append and directory operation survives.
//!
//! A power cut can be scheduled after a number of mutating operations
//! ([`SimFs::cut_power_after`]); from then on every operation fails, as if the
//! machine stopped mid-call. [`SimFs::crash`] then returns the image a reboot
//! would see, as a new file system.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use super::{Fs, ReadableFile, WritableFile};

const SECTOR: u64 = 512;

/// A small deterministic PRNG (SplitMix64) for simulation and tests.
#[derive(Debug, Clone)]
pub struct SimRng(u64);

impl SimRng {
    /// A generator seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        SimRng(seed)
    }
    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n` (`n > 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next_u64()) * u128::from(n)) >> 64) as u64
    }
    /// True with probability `num / den`.
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }
}

/// What kind of crash [`SimFs::crash`] simulates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrashKind {
    /// The process died; the operating system kept everything it was given.
    Process,
    /// The machine lost power; unsynced state is lost or torn at random.
    PowerLoss,
}

#[derive(Debug, Default)]
struct Node {
    data: Vec<u8>,
    durable_len: usize,
    /// Unsynced appends: (offset, len).
    pending: Vec<(u64, u64)>,
}

type NodeRef = Arc<Mutex<Node>>;

#[derive(Debug)]
enum DirOp {
    Create(PathBuf, NodeRef),
    Rename(PathBuf, PathBuf),
    Remove(PathBuf),
}

#[derive(Debug)]
struct State {
    names: BTreeMap<PathBuf, NodeRef>,
    durable_names: BTreeMap<PathBuf, NodeRef>,
    dirs: BTreeSet<PathBuf>,
    dir_log: BTreeMap<PathBuf, Vec<DirOp>>,
    ops_left: Option<u64>,
    powered_off: bool,
    fail_syncs: bool,
    mutating_ops: u64,
}

/// In-memory [`Fs`] with crash simulation. Cloning shares the same state.
#[derive(Debug, Clone)]
pub struct SimFs {
    state: Arc<Mutex<State>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn power_lost() -> io::Error {
    io::Error::other("simulated power loss")
}

fn parent(p: &Path) -> PathBuf {
    p.parent().map(Path::to_path_buf).unwrap_or_default()
}

impl Default for SimFs {
    fn default() -> Self {
        Self::new()
    }
}

impl SimFs {
    /// An empty file system.
    pub fn new() -> Self {
        SimFs {
            state: Arc::new(Mutex::new(State {
                names: BTreeMap::new(),
                durable_names: BTreeMap::new(),
                dirs: BTreeSet::new(),
                dir_log: BTreeMap::new(),
                ops_left: None,
                powered_off: false,
                fail_syncs: false,
                mutating_ops: 0,
            })),
        }
    }

    /// Cuts power after `n` more mutating operations (append, sync, create,
    /// rename, remove, directory sync). The `n + 1`-th fails, and so does
    /// every operation after it.
    pub fn cut_power_after(&self, n: u64) {
        lock(&self.state).ops_left = Some(n);
    }

    /// Cuts power now.
    pub fn cut_power(&self) {
        lock(&self.state).powered_off = true;
    }

    /// Makes every file `sync` fail with an I/O error (data stays unsynced),
    /// without cutting power.
    pub fn set_fail_syncs(&self, fail: bool) {
        lock(&self.state).fail_syncs = fail;
    }

    /// Mutating operations performed so far.
    pub fn mutating_ops(&self) -> u64 {
        lock(&self.state).mutating_ops
    }

    /// Whether power has been cut.
    pub fn is_powered_off(&self) -> bool {
        lock(&self.state).powered_off
    }

    /// The image a restart would see after a crash of `kind`, as a new file
    /// system. `self` is left powered off.
    pub fn crash(&self, kind: CrashKind, rng: &mut SimRng) -> SimFs {
        let mut st = lock(&self.state);
        st.powered_off = true;

        let mut names = st.durable_names.clone();
        for ops in st.dir_log.values() {
            let keep = match kind {
                CrashKind::Process => ops.len(),
                CrashKind::PowerLoss => rng.below(ops.len() as u64 + 1) as usize,
            };
            for op in &ops[..keep] {
                apply_dir_op(&mut names, op);
            }
        }

        let mut images: BTreeMap<*const Mutex<Node>, NodeRef> = BTreeMap::new();
        let mut new_names = BTreeMap::new();
        for (path, node) in names {
            let key = Arc::as_ptr(&node);
            let image = images
                .entry(key)
                .or_insert_with(|| {
                    let n = lock(&node);
                    let data = crash_image(&n, kind, rng);
                    let durable_len = data.len();
                    Arc::new(Mutex::new(Node {
                        data,
                        durable_len,
                        pending: Vec::new(),
                    }))
                })
                .clone();
            new_names.insert(path, image);
        }

        SimFs {
            state: Arc::new(Mutex::new(State {
                durable_names: new_names.clone(),
                names: new_names,
                dirs: st.dirs.clone(),
                dir_log: BTreeMap::new(),
                ops_left: None,
                powered_off: false,
                fail_syncs: false,
                mutating_ops: 0,
            })),
        }
    }

    /// Counts a mutating operation and applies a scheduled power cut.
    fn tick(st: &mut State) -> io::Result<()> {
        if st.powered_off {
            return Err(power_lost());
        }
        if let Some(n) = st.ops_left.as_mut() {
            if *n == 0 {
                st.powered_off = true;
                return Err(power_lost());
            }
            *n -= 1;
        }
        st.mutating_ops += 1;
        Ok(())
    }

    fn check_power(&self) -> io::Result<()> {
        if lock(&self.state).powered_off {
            Err(power_lost())
        } else {
            Ok(())
        }
    }

    fn log_dir_op(st: &mut State, dir: PathBuf, op: DirOp) {
        st.dir_log.entry(dir).or_default().push(op);
    }
}

fn apply_dir_op(names: &mut BTreeMap<PathBuf, NodeRef>, op: &DirOp) {
    match op {
        DirOp::Create(p, n) => {
            names.insert(p.clone(), n.clone());
        }
        DirOp::Rename(from, to) => {
            if let Some(n) = names.remove(from) {
                names.insert(to.clone(), n);
            }
        }
        DirOp::Remove(p) => {
            names.remove(p);
        }
    }
}

fn crash_image(n: &Node, kind: CrashKind, rng: &mut SimRng) -> Vec<u8> {
    if kind == CrashKind::Process {
        return n.data.clone();
    }
    let mut out = n.data[..n.durable_len].to_vec();
    for &(off, len) in &n.pending {
        match rng.below(3) {
            0 => {}
            1 => write_at(&mut out, &n.data, off, off + len),
            _ => {
                // Torn: each sector the append touches persists or not.
                let mut s = off - off % SECTOR;
                while s < off + len {
                    let lo = s.max(off);
                    let hi = (s + SECTOR).min(off + len);
                    if rng.chance(1, 2) {
                        write_at(&mut out, &n.data, lo, hi);
                    }
                    s += SECTOR;
                }
            }
        }
    }
    out
}

fn write_at(out: &mut Vec<u8>, src: &[u8], lo: u64, hi: u64) {
    let (lo, hi) = (lo as usize, hi as usize);
    if out.len() < hi {
        out.resize(hi, 0);
    }
    out[lo..hi].copy_from_slice(&src[lo..hi]);
}

#[derive(Debug)]
struct SimWritable {
    fs: SimFs,
    node: NodeRef,
}

impl WritableFile for SimWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let mut st = lock(&self.fs.state);
        SimFs::tick(&mut st)?;
        let mut n = lock(&self.node);
        let off = n.data.len() as u64;
        n.data.extend_from_slice(data);
        if !data.is_empty() {
            n.pending.push((off, data.len() as u64));
        }
        Ok(())
    }

    fn sync(&mut self) -> io::Result<()> {
        let mut st = lock(&self.fs.state);
        SimFs::tick(&mut st)?;
        if st.fail_syncs {
            return Err(io::Error::other("simulated sync failure"));
        }
        let mut n = lock(&self.node);
        n.durable_len = n.data.len();
        n.pending.clear();
        Ok(())
    }

    fn len(&self) -> u64 {
        lock(&self.node).data.len() as u64
    }
}

#[derive(Debug)]
struct SimReadable {
    fs: SimFs,
    node: NodeRef,
}

impl ReadableFile for SimReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.fs.check_power()?;
        let n = lock(&self.node);
        let lo = usize::try_from(offset).map_err(io::Error::other)?;
        let hi = lo
            .checked_add(buf.len())
            .filter(|&h| h <= n.data.len())
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        buf.copy_from_slice(&n.data[lo..hi]);
        Ok(())
    }

    fn len(&self) -> u64 {
        lock(&self.node).data.len() as u64
    }
}

fn not_found(p: &Path) -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, format!("{}", p.display()))
}

impl Fs for SimFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        if st.powered_off {
            return Err(power_lost());
        }
        // Directories are modelled as always durable; the engine creates them
        // once, before any file inside them.
        let mut p = path.to_path_buf();
        loop {
            st.dirs.insert(p.clone());
            if !p.pop() || p.as_os_str().is_empty() {
                break;
            }
        }
        Ok(())
    }

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let mut st = lock(&self.state);
        SimFs::tick(&mut st)?;
        if st.names.contains_key(path) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{}", path.display()),
            ));
        }
        if !st.dirs.contains(&parent(path)) {
            return Err(not_found(&parent(path)));
        }
        let node: NodeRef = Arc::default();
        st.names.insert(path.to_path_buf(), node.clone());
        SimFs::log_dir_op(
            &mut st,
            parent(path),
            DirOp::Create(path.to_path_buf(), node.clone()),
        );
        Ok(Box::new(SimWritable {
            fs: self.clone(),
            node,
        }))
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let st = lock(&self.state);
        if st.powered_off {
            return Err(power_lost());
        }
        let node = st.names.get(path).cloned().ok_or_else(|| not_found(path))?;
        Ok(Arc::new(SimReadable {
            fs: self.clone(),
            node,
        }))
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        SimFs::tick(&mut st)?;
        let node = st.names.remove(from).ok_or_else(|| not_found(from))?;
        st.names.insert(to.to_path_buf(), node);
        // Logged against the target directory; the engine renames within one
        // directory only.
        SimFs::log_dir_op(
            &mut st,
            parent(to),
            DirOp::Rename(from.to_path_buf(), to.to_path_buf()),
        );
        Ok(())
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        SimFs::tick(&mut st)?;
        st.names.remove(path).ok_or_else(|| not_found(path))?;
        SimFs::log_dir_op(&mut st, parent(path), DirOp::Remove(path.to_path_buf()));
        Ok(())
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        let st = lock(&self.state);
        if st.powered_off {
            return Err(power_lost());
        }
        if !st.dirs.contains(dir) {
            return Err(not_found(dir));
        }
        let mut out: Vec<String> = st
            .names
            .keys()
            .filter(|p| p.parent() == Some(dir))
            .filter_map(|p| p.file_name()?.to_str().map(str::to_owned))
            .collect();
        out.extend(
            st.dirs
                .iter()
                .filter(|p| p.parent() == Some(dir))
                .filter_map(|p| p.file_name()?.to_str().map(str::to_owned)),
        );
        out.sort();
        Ok(out)
    }

    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        SimFs::tick(&mut st)?;
        if let Some(ops) = st.dir_log.remove(dir) {
            for op in &ops {
                apply_dir_op(&mut st.durable_names, op);
            }
        }
        Ok(())
    }

    fn exists(&self, path: &Path) -> bool {
        let st = lock(&self.state);
        st.names.contains_key(path) || st.dirs.contains(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsynced_entry_is_lost_and_synced_data_survives() {
        let fs = SimFs::new();
        let d = Path::new("/db");
        fs.create_dir_all(d).unwrap();
        let mut f = fs.create(&d.join("a")).unwrap();
        f.append(b"hello").unwrap();
        f.sync().unwrap();
        // Entry not durable: a power loss that keeps no directory ops loses it.
        let mut rng = SimRng::new(1);
        let mut lost = false;
        for _ in 0..32 {
            let img = fs.crash(CrashKind::PowerLoss, &mut rng);
            if !img.exists(&d.join("a")) {
                lost = true;
            }
        }
        assert!(lost);

        let fs = SimFs::new();
        fs.create_dir_all(d).unwrap();
        let mut f = fs.create(&d.join("a")).unwrap();
        f.append(b"hello").unwrap();
        f.sync().unwrap();
        fs.sync_dir(d).unwrap();
        f.append(b" world").unwrap();
        for _ in 0..32 {
            let img = fs.crash(CrashKind::PowerLoss, &mut rng);
            let data = img.read_all(&d.join("a")).unwrap();
            assert!(data.starts_with(b"hello"));
            assert!(data.len() <= 11);
        }
    }

    #[test]
    fn power_cut_fails_later_ops() {
        let fs = SimFs::new();
        fs.create_dir_all(Path::new("/d")).unwrap();
        fs.cut_power_after(1);
        let mut f = fs.create(Path::new("/d/x")).unwrap();
        assert!(f.append(b"x").is_err());
        assert!(fs.is_powered_off());
    }
}
