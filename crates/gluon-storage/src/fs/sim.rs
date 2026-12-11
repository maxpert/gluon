//! An in-memory file system that models power loss.
//!
//! Model, chosen to be at least as harsh as ext4/XFS on Linux and APFS:
//!
//! - **Three byte states** (slice 014, the [`WritableFile`] contract).
//!   [`WritableFile::append`] keeps bytes in the writer: they are in the
//!   process, invisible to readers and absent from every crash image.
//!   [`WritableFile::flush`] hands them to the OS as one write;
//!   [`WritableFile::sync`] hands over what is left, then makes the file
//!   durable. Dropping a writer hands its bytes over (as `flush`, errors
//!   ignored), as `std::io::BufWriter` does; the engine never relies on it.
//! - **File data.** Bytes handed to the OS since the file's last `sync` are
//!   pending. At a power loss each pending write (one `flush`, or the
//!   hand-over inside a `sync`) independently survives whole, is lost, or is
//!   torn: a random subset of its 512-byte sectors persists. A later write
//!   can survive while an earlier one is lost; the gap reads as zeros.
//!   Synced bytes always survive.
//! - **Failed sync.** A `sync` that fails still hands its bytes over (the
//!   `write(2)` succeeded), then marks the file's pending writes as lost, as
//!   Linux does after `EIO`: they stay readable until a crash, a later
//!   successful sync does not make them durable, and a power-loss image has
//!   zeros there.
//! - **Directory entries.** Creates, renames, removes and new directories
//!   ([`Fs::create_dir_all`]) are pending until their parent directory is
//!   synced. At a power loss each directory keeps a random prefix of its
//!   pending operations (a metadata journal commits in order). A file whose
//!   entry is not durable is gone, even if its data was synced, and so is
//!   everything under a directory whose entry is not durable. A root
//!   directory is always durable.
//! - **Process crash** ([`CrashKind::Process`]) loses nothing that reached the
//!   file system, and makes nothing durable either: the image sees every
//!   write handed to the OS and every directory operation, and whatever was
//!   pending stays pending (the kernel's page cache is still dirty), so a
//!   later power loss of the image can still drop it. Bytes still in a
//!   writer died with the process: no image has them, and the writer of a
//!   crashed file system hands nothing over afterwards.
//! - **Locks** ([`Fs::lock`], slice 026) are a registry of held paths, shared
//!   by clones. They are process state, not disk state: no file is created,
//!   and a crash image of either kind starts with none held.
//! - **Cross-directory renames** are logged against the target directory
//!   only, so syncing the target makes one durable. Callers still sync both
//!   (target first), as a real file system may need.
//!
//! Known limits of the model (slice 014 review, L2 and L3); both are milder
//! than Linux, so a test passing here does not cover them:
//!
//! - **A process crash mid-`write(2)` is all or nothing.** A `flush` (or the
//!   hand-over inside a `sync`) is one atomic step, so a process crash never
//!   leaves part of it in the image. On Linux a process killed during a
//!   large `write(2)` can leave a short prefix of it in the page cache: a
//!   torn record that recovery must treat as the end of the log.
//! - **After a failed sync the bytes stay readable in a `Process` image.**
//!   The lost writes keep their bytes in `data` until a power loss zeroes
//!   them. On Linux, after `EIO` the kernel may mark those pages clean and
//!   evict them, so a reader after a process crash may already see the old
//!   (or zero) contents instead.
//!
//! A power cut can be scheduled after a number of mutating operations
//! ([`SimFs::cut_power_after`]); from then on every operation fails, as if the
//! machine stopped mid-call. A cut that falls on a `flush` or `sync` strikes
//! after its hand-over: the call fails, and its bytes are an unsynced write.
//! [`SimFs::crash`] then returns the image a reboot would see, as a new file
//! system.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use super::{FileLock, Fs, ReadableFile, WritableFile};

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

#[derive(Debug, Default, Clone)]
struct Node {
    data: Vec<u8>,
    durable_len: usize,
    /// Unsynced appends: (offset, len).
    pending: Vec<(u64, u64)>,
    /// Appends a failed sync dropped: (offset, len). Zeros after a power loss.
    lost: Vec<(u64, u64)>,
}

impl Node {
    /// A sync of this file: makes its pending appends durable, or on failure
    /// marks them lost.
    fn sync(&mut self, fail: bool) -> io::Result<()> {
        if fail {
            let pending = std::mem::take(&mut self.pending);
            self.lost.extend(pending);
            return Err(io::Error::other("simulated sync failure"));
        }
        self.durable_len = self.data.len();
        self.pending.clear();
        Ok(())
    }
}

type NodeRef = Arc<Mutex<Node>>;

#[derive(Debug)]
enum DirOp {
    Create(PathBuf, NodeRef),
    Rename(PathBuf, PathBuf),
    Remove(PathBuf),
    Mkdir(PathBuf),
}

#[derive(Debug)]
struct State {
    names: BTreeMap<PathBuf, NodeRef>,
    durable_names: BTreeMap<PathBuf, NodeRef>,
    dirs: BTreeSet<PathBuf>,
    durable_dirs: BTreeSet<PathBuf>,
    dir_log: BTreeMap<PathBuf, Vec<DirOp>>,
    ops_left: Option<u64>,
    powered_off: bool,
    fail_syncs: bool,
    mutating_ops: u64,
    /// Nonces drawn so far ([`Fs::nonce`]); a crash image starts again at 0.
    nonces: u64,
    /// Paths locked by [`Fs::lock`] and not yet released. A crash image
    /// starts with none: a dead process holds no lock.
    locks: BTreeSet<PathBuf>,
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
                durable_dirs: BTreeSet::new(),
                dir_log: BTreeMap::new(),
                ops_left: None,
                powered_off: false,
                fail_syncs: false,
                mutating_ops: 0,
                nonces: 0,
                locks: BTreeSet::new(),
            })),
        }
    }

    /// Cuts power after `n` more mutating operations (append, a flush with
    /// bytes to hand over, sync, create, rename, remove, directory sync). The
    /// `n + 1`-th fails, and so does every operation after it. A flush or
    /// sync that the cut fails still hands its bytes to the OS first.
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
        let image = match kind {
            CrashKind::Process => process_image(&st),
            CrashKind::PowerLoss => power_loss_image(&st, rng),
        };
        SimFs {
            state: Arc::new(Mutex::new(image)),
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

    /// [`SimFs::tick`] for an operation that hands bytes to the OS (a
    /// `flush`, or the first half of a `sync`): returns whether the hand-over
    /// happens, and the operation's result. A cut scheduled on this
    /// operation strikes after the hand-over; with the power already off,
    /// nothing is handed over. A failed operation is not counted.
    fn tick_hand_over(st: &mut State) -> (bool, io::Result<()>) {
        if st.powered_off {
            return (false, Err(power_lost()));
        }
        if st.ops_left == Some(0) {
            st.powered_off = true;
            return (true, Err(power_lost()));
        }
        (true, Self::tick(st))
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

fn apply_dir_op(names: &mut BTreeMap<PathBuf, NodeRef>, dirs: &mut BTreeSet<PathBuf>, op: &DirOp) {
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
        DirOp::Mkdir(p) => {
            dirs.insert(p.clone());
        }
    }
}

/// Whether `p` has no parent directory to hold its entry (a root).
fn is_root(p: &Path) -> bool {
    p.parent().is_none_or(|q| q.as_os_str().is_empty())
}

/// A fresh, powered state.
fn image_state(
    names: BTreeMap<PathBuf, NodeRef>,
    durable_names: BTreeMap<PathBuf, NodeRef>,
    dirs: BTreeSet<PathBuf>,
    durable_dirs: BTreeSet<PathBuf>,
    dir_log: BTreeMap<PathBuf, Vec<DirOp>>,
) -> State {
    State {
        names,
        durable_names,
        dirs,
        durable_dirs,
        dir_log,
        ops_left: None,
        powered_off: false,
        fail_syncs: false,
        mutating_ops: 0,
        nonces: 0,
        locks: BTreeSet::new(),
    }
}

/// After a process crash: everything stays visible, and everything pending
/// (appends, lost ranges, directory operations) stays pending. Nodes are
/// copied so that the image is independent of the crashed file system.
fn process_image(st: &State) -> State {
    let mut copies: BTreeMap<*const Mutex<Node>, NodeRef> = BTreeMap::new();
    let mut copy = |n: &NodeRef| -> NodeRef {
        copies
            .entry(Arc::as_ptr(n))
            .or_insert_with(|| Arc::new(Mutex::new(lock(n).clone())))
            .clone()
    };
    let mut map_names = |m: &BTreeMap<PathBuf, NodeRef>| -> BTreeMap<PathBuf, NodeRef> {
        m.iter().map(|(p, n)| (p.clone(), copy(n))).collect()
    };
    let names = map_names(&st.names);
    let durable_names = map_names(&st.durable_names);
    let dir_log = st
        .dir_log
        .iter()
        .map(|(d, ops)| {
            let ops = ops
                .iter()
                .map(|op| match op {
                    DirOp::Create(p, n) => DirOp::Create(p.clone(), copy(n)),
                    DirOp::Rename(a, b) => DirOp::Rename(a.clone(), b.clone()),
                    DirOp::Remove(p) => DirOp::Remove(p.clone()),
                    DirOp::Mkdir(p) => DirOp::Mkdir(p.clone()),
                })
                .collect();
            (d.clone(), ops)
        })
        .collect();
    image_state(
        names,
        durable_names,
        st.dirs.clone(),
        st.durable_dirs.clone(),
        dir_log,
    )
}

/// After a power loss: durable state, plus a random prefix of each
/// directory's pending operations, plus a random fate for each pending append.
fn power_loss_image(st: &State, rng: &mut SimRng) -> State {
    let mut names = st.durable_names.clone();
    let mut dirs = st.durable_dirs.clone();
    for ops in st.dir_log.values() {
        let keep = rng.below(ops.len() as u64 + 1) as usize;
        for op in &ops[..keep] {
            apply_dir_op(&mut names, &mut dirs, op);
        }
    }
    // A directory whose own entry did not survive takes its content with it.
    // Parents sort before their children, so one pass suffices.
    let mut kept_dirs = BTreeSet::new();
    for d in dirs {
        if is_root(&d) || d.parent().is_some_and(|p| kept_dirs.contains(p)) {
            kept_dirs.insert(d);
        }
    }
    names.retain(|p, _| p.parent().is_some_and(|d| kept_dirs.contains(d)));

    let mut images: BTreeMap<*const Mutex<Node>, NodeRef> = BTreeMap::new();
    let mut new_names = BTreeMap::new();
    for (path, node) in names {
        let image = images
            .entry(Arc::as_ptr(&node))
            .or_insert_with(|| {
                let data = power_loss_data(&lock(&node), rng);
                let durable_len = data.len();
                Arc::new(Mutex::new(Node {
                    data,
                    durable_len,
                    ..Node::default()
                }))
            })
            .clone();
        new_names.insert(path, image);
    }
    image_state(
        new_names.clone(),
        new_names,
        kept_dirs.clone(),
        kept_dirs,
        BTreeMap::new(),
    )
}

fn power_loss_data(n: &Node, rng: &mut SimRng) -> Vec<u8> {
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
    // What a failed sync dropped never reaches the disk.
    for &(off, len) in &n.lost {
        let lo = (off as usize).min(out.len());
        let hi = ((off + len) as usize).min(out.len());
        out[lo..hi].fill(0);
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

/// A writer. `buf` holds the bytes still in the process (state 1 of the
/// [`WritableFile`] contract); the node holds what was handed to the OS.
#[derive(Debug)]
struct SimWritable {
    fs: SimFs,
    node: NodeRef,
    buf: Vec<u8>,
}

/// Hands `buf` to the OS as one pending write of `node`. The caller holds
/// the state lock and has ticked, so that the tick and the hand-over are one
/// step.
fn hand_over(node: &NodeRef, buf: &mut Vec<u8>) {
    if buf.is_empty() {
        return;
    }
    let mut n = lock(node);
    let off = n.data.len() as u64;
    n.data.extend_from_slice(buf);
    n.pending.push((off, buf.len() as u64));
    buf.clear();
}

impl WritableFile for SimWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let mut st = lock(&self.fs.state);
        SimFs::tick(&mut st)?;
        self.buf.extend_from_slice(data);
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let mut st = lock(&self.fs.state);
        let (handed, r) = SimFs::tick_hand_over(&mut st);
        if handed {
            hand_over(&self.node, &mut self.buf);
        }
        r
    }

    fn sync(&mut self) -> io::Result<()> {
        let mut st = lock(&self.fs.state);
        let (handed, r) = SimFs::tick_hand_over(&mut st);
        if handed {
            hand_over(&self.node, &mut self.buf);
        }
        r?;
        lock(&self.node).sync(st.fail_syncs)
    }

    fn len(&self) -> u64 {
        lock(&self.node).data.len() as u64 + self.buf.len() as u64
    }
}

impl Drop for SimWritable {
    /// Hands what is still in the process to the OS, ignoring errors, as
    /// `std::io::BufWriter` does. After a crash (power off) it does nothing.
    fn drop(&mut self) {
        let _ = self.flush();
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

/// A lock held on a [`SimFs`]; dropping it releases the path in the
/// registry of the file system it was taken on (a crash image has its own).
#[derive(Debug)]
struct SimLock {
    fs: SimFs,
    path: PathBuf,
}

impl FileLock for SimLock {}

impl Drop for SimLock {
    fn drop(&mut self) {
        lock(&self.fs.state).locks.remove(&self.path);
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
        // Not counted as a mutating operation: the engine creates its
        // directories once, before the work a power cut is aimed at. Each new
        // directory is a pending entry in its parent; a root is durable.
        let mut missing = Vec::new();
        let mut p = path.to_path_buf();
        loop {
            if !st.dirs.contains(&p) {
                missing.push(p.clone());
            }
            if !p.pop() || p.as_os_str().is_empty() {
                break;
            }
        }
        for d in missing.into_iter().rev() {
            st.dirs.insert(d.clone());
            if is_root(&d) {
                st.durable_dirs.insert(d);
            } else {
                SimFs::log_dir_op(&mut st, parent(&d), DirOp::Mkdir(d));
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
            buf: Vec::new(),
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
        // Logged against the target directory, as one atomic operation. The
        // engine renames within one directory, except open's moves into
        // `lost+found` (slice 026), which sync the target, then the source.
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
            let State {
                durable_names,
                durable_dirs,
                ..
            } = &mut *st;
            for op in &ops {
                apply_dir_op(durable_names, durable_dirs, op);
            }
        }
        Ok(())
    }

    fn exists(&self, path: &Path) -> bool {
        let st = lock(&self.state);
        st.names.contains_key(path) || st.dirs.contains(path)
    }

    fn sync_file(&self, path: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        SimFs::tick(&mut st)?;
        let node = st.names.get(path).cloned().ok_or_else(|| not_found(path))?;
        lock(&node).sync(st.fail_syncs)
    }

    /// `SimRng::new(i).next_u64()` for the `i`-th draw on this file system
    /// (shared by its clones, not carried over by [`SimFs::crash`]). It is
    /// neither a mutating operation nor a draw from any caller's `SimRng`,
    /// so it changes no crash image.
    fn nonce(&self) -> u64 {
        let mut st = lock(&self.state);
        let i = st.nonces;
        st.nonces += 1;
        SimRng::new(i).next_u64()
    }

    /// Slice 026: a registry of held paths, shared by clones; a crash image
    /// starts with an empty one ([`SimFs::crash`]). No file is created and
    /// nothing is counted as a mutating operation, so locking changes no
    /// crash image. A held path is a [`io::ErrorKind::WouldBlock`] error, as
    /// [`super::StdFs`] reports it; the parent directory must exist.
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        let mut st = lock(&self.state);
        if st.powered_off {
            return Err(power_lost());
        }
        if !st.dirs.contains(&parent(path)) {
            return Err(not_found(&parent(path)));
        }
        if !st.locks.insert(path.to_path_buf()) {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!("{} is locked", path.display()),
            ));
        }
        Ok(Box::new(SimLock {
            fs: self.clone(),
            path: path.to_path_buf(),
        }))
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
        fs.sync_dir(Path::new("/")).unwrap(); // 13b: `/db` itself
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

    /// Images of `n` power losses of `fs`.
    fn power_losses(fs: &SimFs, n: usize, seed: u64) -> Vec<SimFs> {
        let mut rng = SimRng::new(seed);
        (0..n)
            .map(|_| fs.crash(CrashKind::PowerLoss, &mut rng))
            .collect()
    }

    /// A file system with `/db` durable (root synced).
    fn durable_db() -> SimFs {
        let fs = SimFs::new();
        fs.create_dir_all(Path::new("/db")).unwrap();
        fs.sync_dir(Path::new("/")).unwrap();
        fs
    }

    /// 13a: a process crash keeps unsynced appends and directory operations
    /// readable but still pending, so a later power loss can drop them.
    #[test]
    fn process_crash_keeps_unsynced_state_pending() {
        let fs = durable_db();
        let q = Path::new("/db/y");
        let mut g = fs.create(q).unwrap();
        g.append(b"synced").unwrap();
        g.sync().unwrap();
        fs.sync_dir(Path::new("/db")).unwrap();
        g.append(b" and not").unwrap();
        g.flush().unwrap(); // slice 014: handed to the OS, not synced
        let p = Path::new("/db/x");
        let mut f = fs.create(p).unwrap();
        f.append(&[7u8; 4096]).unwrap(); // data and entry never synced
        f.flush().unwrap();

        let img = fs.crash(CrashKind::Process, &mut SimRng::new(1));
        assert_eq!(img.read_all(p).unwrap(), vec![7u8; 4096]);
        assert_eq!(img.read_all(q).unwrap(), b"synced and not");

        let (mut entry_lost, mut data_lost, mut tail_lost) = (false, false, false);
        for img2 in power_losses(&img, 64, 2) {
            match img2.read_all(p) {
                Err(_) => entry_lost = true,
                Ok(b) => data_lost |= b != vec![7u8; 4096],
            }
            let y = img2.read_all(q).unwrap();
            assert!(y.starts_with(b"synced"));
            tail_lost |= y.len() < 14;
        }
        assert!(
            entry_lost,
            "an unsynced entry survived every later power loss"
        );
        assert!(data_lost, "unsynced data survived every later power loss");
        assert!(
            tail_lost,
            "an unsynced append survived every later power loss"
        );

        // A second process crash carries the pending state on again.
        let img3 = img.crash(CrashKind::Process, &mut SimRng::new(3));
        assert!(
            power_losses(&img3, 64, 4)
                .iter()
                .any(|i| i.read_all(p).map(|b| b.len()).unwrap_or(0) != 4096)
        );
    }

    /// 13a: syncing after a process crash makes the carried state durable.
    #[test]
    fn sync_after_a_process_crash_makes_it_durable() {
        let fs = durable_db();
        let p = Path::new("/db/x");
        let mut f = fs.create(p).unwrap();
        f.append(&[7u8; 4096]).unwrap();
        f.flush().unwrap(); // slice 014: handed to the OS, not synced
        let img = fs.crash(CrashKind::Process, &mut SimRng::new(1));
        img.sync_file(p).unwrap();
        img.sync_dir(Path::new("/db")).unwrap();
        for i in power_losses(&img, 32, 5) {
            assert_eq!(i.read_all(p).unwrap(), vec![7u8; 4096]);
        }
    }

    /// 13b: a new directory is durable only after its parent is synced.
    #[test]
    fn create_dir_all_is_pending_until_the_parent_is_synced() {
        let p = Path::new("/a/b/f");
        let setup = |sync_parents: bool| {
            let fs = SimFs::new();
            fs.create_dir_all(Path::new("/a/b")).unwrap();
            let mut f = fs.create(p).unwrap();
            f.append(b"data").unwrap();
            f.sync().unwrap();
            fs.sync_dir(Path::new("/a/b")).unwrap();
            if sync_parents {
                fs.sync_dir(Path::new("/")).unwrap();
                fs.sync_dir(Path::new("/a")).unwrap();
            }
            fs
        };
        let imgs = power_losses(&setup(false), 64, 6);
        assert!(
            imgs.iter()
                .any(|i| !i.exists(p) && !i.exists(Path::new("/a"))),
            "an unsynced directory survived every power loss"
        );
        for i in &imgs {
            // A directory without its parent is gone, and so is its content.
            assert!(i.exists(Path::new("/a")) || !i.exists(Path::new("/a/b")));
            assert!(i.exists(Path::new("/a/b")) || !i.exists(p));
            if i.exists(Path::new("/a/b")) {
                assert_eq!(i.read_all(p).unwrap(), b"data");
                assert_eq!(i.list(Path::new("/a/b")).unwrap(), vec!["f".to_owned()]);
            } else {
                assert!(i.list(Path::new("/a/b")).is_err());
            }
        }

        for i in power_losses(&setup(true), 32, 7) {
            assert_eq!(i.read_all(p).unwrap(), b"data");
        }
    }

    /// 13c: a failed sync loses that file's pending appends for good: a later
    /// successful sync does not make them durable, and an image has zeros.
    #[test]
    fn failed_sync_loses_pending_appends() {
        let fs = durable_db();
        let p = Path::new("/db/x");
        let mut f = fs.create(p).unwrap();
        fs.sync_dir(Path::new("/db")).unwrap();
        f.append(b"hello").unwrap();
        f.sync().unwrap();
        f.append(b" world").unwrap();
        fs.set_fail_syncs(true);
        assert!(f.sync().is_err());
        fs.set_fail_syncs(false);
        f.append(b"!").unwrap();
        f.sync().unwrap();
        // Still readable until the crash.
        assert_eq!(fs.read_all(p).unwrap(), b"hello world!");
        for i in power_losses(&fs, 32, 8) {
            assert_eq!(i.read_all(p).unwrap(), b"hello\0\0\0\0\0\0!");
        }
        // A process crash keeps them readable; a later power loss drops them.
        let img = fs.crash(CrashKind::Process, &mut SimRng::new(9));
        for i in power_losses(&img, 8, 10) {
            assert_eq!(i.read_all(p).unwrap(), b"hello\0\0\0\0\0\0!");
        }
    }

    /// 13c: the same through `sync_file`.
    #[test]
    fn failed_sync_file_loses_pending_appends() {
        let fs = durable_db();
        let p = Path::new("/db/x");
        let mut f = fs.create(p).unwrap();
        fs.sync_dir(Path::new("/db")).unwrap();
        f.append(b"abc").unwrap();
        f.flush().unwrap(); // slice 014: handed to the OS, not synced
        fs.set_fail_syncs(true);
        assert!(fs.sync_file(p).is_err());
        fs.set_fail_syncs(false);
        fs.sync_file(p).unwrap();
        for i in power_losses(&fs, 16, 11) {
            assert_eq!(i.read_all(p).unwrap(), b"\0\0\0");
        }
    }

    /// 13d: `sync_file` makes a file's appends durable, by path.
    #[test]
    fn sync_file_by_path() {
        let fs = durable_db();
        let p = Path::new("/db/x");
        let mut f = fs.create(p).unwrap();
        fs.sync_dir(Path::new("/db")).unwrap();
        f.append(&[3u8; 3000]).unwrap();
        f.flush().unwrap(); // slice 014: handed to the OS before the drop
        drop(f);
        fs.sync_file(p).unwrap();
        assert_eq!(
            fs.sync_file(Path::new("/db/none")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        for i in power_losses(&fs, 32, 12) {
            assert_eq!(i.read_all(p).unwrap(), vec![3u8; 3000]);
        }
        // `crash` left `fs` powered off.
        assert!(fs.sync_file(p).is_err());
    }

    /// Slice 014: a flush with nothing in the process does nothing: it is
    /// not a mutating operation, and it succeeds even with the power off
    /// (there is no OS write to fail). A non-empty one fails then.
    #[test]
    fn an_empty_flush_does_nothing() {
        let fs = durable_db();
        let mut f = fs.create(Path::new("/db/x")).unwrap();
        f.append(b"abc").unwrap();
        f.flush().unwrap();
        let before = fs.mutating_ops();
        f.flush().unwrap();
        assert_eq!(fs.mutating_ops(), before);
        fs.cut_power();
        f.flush().unwrap();
        f.append(b"d").unwrap_err();
        assert_eq!(f.len(), 3);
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
