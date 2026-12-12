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
//!   [`SimFs::set_partial_process_writes`] (slice 030) models it on demand.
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
//!
//! # Opt-in faults and harsher outcomes (slice 030)
//!
//! Every item below is off by default, and while off it changes nothing: no
//! operation count, no draw from any [`SimRng`], no byte of any image. The
//! three model knobs (zero extension, partial process writes, counted
//! directory creation), and the capacity of slice 032, carry over to crash
//! images and [`SimFs::fork`]s;
//! armed faults, short writes, a scheduled cut and `set_fail_syncs` do not.
//!
//! - **Targeted errors with continued operation**
//!   ([`SimFs::fail_next`], gap G2 and G10). The next `count` operations of
//!   one kind ([`SimOp`]) on a path the predicate accepts fail with the given
//!   [`io::ErrorKind`]; everything else keeps working. A mutating operation
//!   is counted (and a scheduled cut strikes) before the fault is checked.
//!   What a failed operation leaves behind:
//!   - `Append`: nothing is appended. With short writes on
//!     ([`SimFs::set_short_writes`]), the bytes still in the process plus a
//!     random strict prefix of the new data are handed to the OS as one
//!     pending write (a `write(2)` that stopped short), and the process
//!     buffer is emptied.
//!   - `Flush`: the bytes in the process are dropped (as `StdFs`'s writer
//!     drops its buffer on error, so no retry writes them twice); with short
//!     writes, a random strict prefix of them is handed over first.
//!   - `Sync` (a writer's) and `SyncFile`: the hand-over succeeds, then the
//!     sync fails as `set_fail_syncs` makes it fail: the file's pending
//!     writes are lost for good (fsyncgate).
//!   - `SyncDir`: the directory's pending operations are dropped: still
//!     visible until a crash, never made durable by a later `sync_dir`.
//!   - `Create`, `CreateDir`, `Rename`, `Remove`: nothing changes.
//!   - `Read`, `List`, `Open`: the call fails; nothing is counted.
//! - **Zero extension on power loss** ([`SimFs::set_zero_extend`], G5). A
//!   file with pending writes may come back as long as the end of one of
//!   them, with zeros wherever no data survived: the size reached the disk,
//!   the data did not.
//! - **Partial process writes** ([`SimFs::set_partial_process_writes`],
//!   G6). The hand-over a power cut struck (a `flush`, or the first half of
//!   a `sync`) was a `write(2)` in flight; a [`CrashKind::Process`] image
//!   keeps only a random prefix of it, as Linux may after `kill -9`.
//! - **Rot** ([`SimFs::rot`], G8). Flips one bit inside the synced range of
//!   a file, as a bad sector or a misdirected write would. Durable bytes are
//!   changed in place, so every later image has the flip.
//! - **Counted directory creation** ([`SimFs::set_count_create_dir`], G9).
//!   Each directory [`Fs::create_dir_all`] creates is a mutating operation,
//!   so a cut can land between two of them, or between one and the sync of
//!   its parent.
//!
//! # Capacity (slice 032)
//!
//! [`SimFs::set_capacity`] bounds the bytes held by all files of the
//! running image ([`SimFs::used_bytes`]: every byte handed to the OS, durable
//! or pending, of every file that has a name; bytes still in a writer are
//! not held). Off (`None`) by default, and while off it changes nothing.
//! The capacity is a model knob: it carries over to crash images and forks.
//!
//! - An `append` that would take the bytes held, plus the bytes its writer
//!   still holds, past the capacity fails with
//!   [`io::ErrorKind::StorageFull`] and appends nothing. With short writes on
//!   ([`SimFs::set_short_writes`]), the bytes in the process plus a prefix
//!   of the new data, exactly up to the capacity, are handed to the OS
//!   first, and the process buffer is emptied (a `write(2)` that filled the
//!   disk).
//! - A hand-over (`flush`, or the first half of a `sync`) that would go
//!   past it, because another writer handed bytes over meanwhile, fails the
//!   same way: the process buffer is dropped (short writes on: what fits is
//!   handed over first). A `sync` that fails so never reaches the disk
//!   flush, so it loses no pending write. Each counts as a mutating
//!   operation; an armed fault or a scheduled cut on it comes first.
//! - A `create` or `rename` fails the same way, changing nothing, if the
//!   bytes held after it would be past the capacity (only possible when the
//!   capacity was set below what is already held; a rename over a file
//!   frees that file's bytes).
//! - `remove`, and anything that shortens a file (a power loss dropping
//!   pending bytes), free space at once in the running image. A power loss
//!   that brings back a file whose `remove` was not durable may leave an
//!   image above its capacity; then every write fails until space is freed.
//! - Directories hold no bytes.
//!
//! [`SimFs::full_rejections`] counts the operations the capacity failed.
//!
//! # Zero runs (slice 032)
//!
//! A file's bytes are kept as runs of literal bytes and runs of zeros: a
//! hand-over of at least 4 KiB that is all zero holds no memory, so the
//! engine's `RESERVE` file (256 MiB at the default options) and a test's
//! filler cost nothing, in the running image or in any crash image. Every
//! read, crash outcome and byte count is the same as with a flat buffer.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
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

/// An operation kind that [`SimFs::fail_next`] can fail (slice 030).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimOp {
    /// [`WritableFile::append`].
    Append,
    /// [`WritableFile::flush`] with bytes to hand over.
    Flush,
    /// [`WritableFile::sync`].
    Sync,
    /// [`Fs::sync_file`].
    SyncFile,
    /// [`Fs::sync_dir`]; the predicate sees the directory.
    SyncDir,
    /// [`Fs::create`].
    Create,
    /// [`Fs::create_dir_all`] (any call, whether or not it creates); the
    /// predicate sees the path it was given.
    CreateDir,
    /// [`Fs::rename`]; the predicate sees both paths, and either matches.
    Rename,
    /// [`Fs::remove`].
    Remove,
    /// [`ReadableFile::read_exact_at`] (and so the default `read_block`).
    Read,
    /// [`Fs::list`]; the predicate sees the directory.
    List,
    /// [`Fs::open`].
    Open,
}

/// What [`SimFs::rot`] changed: bit `mask` of the byte at `offset` of
/// `path` was flipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rot {
    /// The file.
    pub path: PathBuf,
    /// The byte's offset, inside the file's synced range.
    pub offset: u64,
    /// The flipped bit (one bit set).
    pub mask: u8,
}

type PathPred = Arc<dyn Fn(&Path) -> bool + Send + Sync>;

/// One armed fault of [`SimFs::fail_next`].
struct Fault {
    op: SimOp,
    pred: PathPred,
    kind: io::ErrorKind,
    left: u64,
}

impl fmt::Debug for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fault")
            .field("op", &self.op)
            .field("kind", &self.kind)
            .field("left", &self.left)
            .finish_non_exhaustive()
    }
}

/// The model knobs of slice 030 that carry over to crash images.
#[derive(Debug, Default, Clone, Copy)]
struct Knobs {
    zero_extend: bool,
    partial_process_writes: bool,
    count_create_dir: bool,
    /// Slice 032: the most bytes all files may hold; `None` = unbounded.
    capacity: Option<u64>,
}

#[derive(Debug, Default, Clone)]
struct Node {
    /// Slice 032: runs of bytes and of zeros (see [`Data`]).
    data: Data,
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
    Rmdir(PathBuf),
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
    /// Slice 030: faults armed by [`SimFs::fail_next`], checked in order.
    faults: Vec<Fault>,
    /// Slice 030: operations failed by an armed fault so far.
    faults_fired: u64,
    /// Slice 030: draws the length of a short write; `None` = off.
    short_writes: Option<SimRng>,
    /// Slice 030: the model knobs, carried over to crash images.
    knobs: Knobs,
    /// Slice 030: the hand-over a power cut struck (node, offset, length):
    /// the `write(2)` in flight when the machine stopped.
    in_flight: Option<(NodeRef, u64, u64)>,
    /// Slice 032: operations the capacity failed so far.
    full_rejections: u64,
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
                faults: Vec::new(),
                faults_fired: 0,
                short_writes: None,
                knobs: Knobs::default(),
                in_flight: None,
                full_rejections: 0,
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

    /// Slice 032: removes a cut scheduled by [`SimFs::cut_power_after`] and
    /// returns the mutating operations it had left, so that a harness can
    /// do work of its own (such as filling the disk) that the cut must not
    /// strike, then schedule it again with `cut_power_after`.
    pub fn take_cut(&self) -> Option<u64> {
        lock(&self.state).ops_left.take()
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
            CrashKind::Process => process_image(&st, Some(rng)),
            CrashKind::PowerLoss => power_loss_image(&st, rng),
        };
        SimFs {
            state: Arc::new(Mutex::new(image)),
        }
    }

    /// Slice 030: a copy of the file system as it is now, as a new file
    /// system, leaving `self` running: the image a process crash would leave
    /// at this instant, with no write in flight. Model knobs (and, slice
    /// 032, the capacity) carry over;
    /// faults, locks and a scheduled cut do not. For dry runs, such as
    /// measuring how many mutating operations an open takes.
    pub fn fork(&self) -> SimFs {
        let st = lock(&self.state);
        SimFs {
            state: Arc::new(Mutex::new(process_image(&st, None))),
        }
    }

    /// Slice 030 (G2, G10): fails the next `count` operations of kind `op`
    /// on a path `path` accepts with `kind`, and lets every other operation
    /// through. See the module docs for what each failed operation leaves
    /// behind. Faults armed earlier are checked first; each operation fires
    /// at most one fault.
    pub fn fail_next(
        &self,
        op: SimOp,
        path: impl Fn(&Path) -> bool + Send + Sync + 'static,
        kind: io::ErrorKind,
        count: u64,
    ) {
        if count == 0 {
            return;
        }
        lock(&self.state).faults.push(Fault {
            op,
            pred: Arc::new(path),
            kind,
            left: count,
        });
    }

    /// Disarms every fault [`SimFs::fail_next`] armed.
    pub fn clear_faults(&self) {
        lock(&self.state).faults.clear();
    }

    /// How many operations an armed fault has failed so far.
    pub fn faults_fired(&self) -> u64 {
        lock(&self.state).faults_fired
    }

    /// Slice 030 (G2): with `Some(seed)`, a failed `Append` or `Flush` hands
    /// a random strict prefix of its bytes to the OS (a short `write(2)`),
    /// lengths drawn from `SimRng::new(seed)`. `None`, the default, hands
    /// nothing over. Slice 032: a write the capacity fails hands over
    /// exactly what fits (no draw), and a short write never goes past it.
    pub fn set_short_writes(&self, seed: Option<u64>) {
        lock(&self.state).short_writes = seed.map(SimRng::new);
    }

    /// Slice 030 (G5): whether a power loss may extend a file to the end of
    /// one of its pending writes, filled with zeros where no data survived.
    pub fn set_zero_extend(&self, on: bool) {
        lock(&self.state).knobs.zero_extend = on;
    }

    /// Slice 030 (G6): whether a [`CrashKind::Process`] image keeps only a
    /// random prefix of the hand-over a power cut struck.
    pub fn set_partial_process_writes(&self, on: bool) {
        lock(&self.state).knobs.partial_process_writes = on;
    }

    /// Slice 030 (G9): whether each directory [`Fs::create_dir_all`] creates
    /// counts as a mutating operation (and can be cut).
    pub fn set_count_create_dir(&self, on: bool) {
        lock(&self.state).knobs.count_create_dir = on;
    }

    /// Slice 032: bounds the bytes all files may hold
    /// ([`SimFs::used_bytes`]) to `cap`; `None`, the default, removes the
    /// bound. See the module docs ("Capacity") for what fails. Setting it
    /// below what is held already is allowed: every write then fails until
    /// space is freed. It carries over to crash images and forks.
    pub fn set_capacity(&self, cap: Option<u64>) {
        lock(&self.state).knobs.capacity = cap;
    }

    /// Slice 032: the capacity [`SimFs::set_capacity`] set.
    pub fn capacity(&self) -> Option<u64> {
        lock(&self.state).knobs.capacity
    }

    /// Slice 032: the bytes held by all files of the running image: every
    /// byte handed to the OS, durable or pending, of every file that has a
    /// name. Bytes still in a writer are not counted.
    pub fn used_bytes(&self) -> u64 {
        used(&lock(&self.state))
    }

    /// Slice 032: how many operations the capacity has failed on this file
    /// system (not carried over by a crash or a fork).
    pub fn full_rejections(&self) -> u64 {
        lock(&self.state).full_rejections
    }

    /// Slice 032: the bytes that still fit under the capacity, or `None`
    /// with no capacity set.
    fn room(st: &State) -> Option<u64> {
        st.knobs.capacity.map(|c| c.saturating_sub(used(st)))
    }

    /// Slice 032: counts a rejection and returns its error.
    fn no_space(st: &mut State, what: &str, p: &Path) -> io::Error {
        st.full_rejections += 1;
        io::Error::new(
            io::ErrorKind::StorageFull,
            format!(
                "simulated full disk ({what} {}; capacity {:?})",
                p.display(),
                st.knobs.capacity
            ),
        )
    }

    /// Slice 032: a `create` or `rename` fails if the bytes held after it,
    /// `used(st) - freed`, would be past the capacity.
    fn check_held(st: &mut State, freed: u64, what: &str, p: &Path) -> io::Result<()> {
        match st.knobs.capacity {
            Some(c) if used(st).saturating_sub(freed) > c => Err(SimFs::no_space(st, what, p)),
            _ => Ok(()),
        }
    }

    /// Slice 030 (G8): flips one random bit of one random byte inside the
    /// synced range of a random file that `path` accepts, and returns what
    /// it flipped; `None` if no such file has a synced byte. Rot is not an
    /// operation: it is not counted and works with the power off.
    pub fn rot(&self, rng: &mut SimRng, path: impl Fn(&Path) -> bool) -> Option<Rot> {
        let st = lock(&self.state);
        let files: Vec<(&PathBuf, &NodeRef)> = st
            .names
            .iter()
            .filter(|(p, n)| path(p) && lock(n).durable_len > 0)
            .collect();
        if files.is_empty() {
            return None;
        }
        let (p, node) = files[rng.below(files.len() as u64) as usize];
        let mut n = lock(node);
        let offset = rng.below(n.durable_len as u64);
        let mask = 1u8 << rng.below(8);
        n.data.xor(offset as usize, mask);
        Some(Rot {
            path: p.clone(),
            offset,
            mask,
        })
    }

    /// The first armed fault for `op` whose predicate accepts one of
    /// `paths`, consumed: its error.
    fn take_fault(st: &mut State, op: SimOp, paths: &[&Path]) -> Option<io::Error> {
        let i = st
            .faults
            .iter()
            .position(|f| f.op == op && f.left > 0 && paths.iter().any(|p| (f.pred)(p)))?;
        let f = &mut st.faults[i];
        f.left -= 1;
        let kind = f.kind;
        if f.left == 0 {
            st.faults.remove(i);
        }
        st.faults_fired += 1;
        let shown: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
        Some(io::Error::new(
            kind,
            format!("simulated {op:?} failure: {}", shown.join(" -> ")),
        ))
    }

    /// The length of a short write of `len` bytes: below `len`, or 0 with
    /// short writes off.
    fn short_len(st: &mut State, len: usize) -> usize {
        match st.short_writes.as_mut() {
            Some(r) if len > 0 => r.below(len as u64) as usize,
            _ => 0,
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

    /// For an operation that is not counted: fails with the power off, or
    /// with an armed fault (slice 030).
    fn check_op(&self, op: SimOp, paths: &[&Path]) -> io::Result<()> {
        let mut st = lock(&self.state);
        if st.powered_off {
            return Err(power_lost());
        }
        match SimFs::take_fault(&mut st, op, paths) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// [`SimFs::tick`], then an armed fault (slice 030).
    fn tick_op(st: &mut State, op: SimOp, paths: &[&Path]) -> io::Result<()> {
        SimFs::tick(st)?;
        match SimFs::take_fault(st, op, paths) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn log_dir_op(st: &mut State, dir: PathBuf, op: DirOp) {
        st.dir_log.entry(dir).or_default().push(op);
    }

    /// Makes the directory `d`, whose parent exists: a pending entry in
    /// its parent, or durable if it is a root. One mutating operation with
    /// `set_count_create_dir`.
    fn make_dir(st: &mut State, d: PathBuf) -> io::Result<()> {
        if st.knobs.count_create_dir {
            SimFs::tick(st)?;
        }
        st.dirs.insert(d.clone());
        if is_root(&d) {
            st.durable_dirs.insert(d);
        } else {
            SimFs::log_dir_op(st, parent(&d), DirOp::Mkdir(d));
        }
        Ok(())
    }
}

/// Slice 032: the bytes held by every file that has a name, each node once.
fn used(st: &State) -> u64 {
    let mut seen: BTreeSet<*const Mutex<Node>> = BTreeSet::new();
    let mut total = 0u64;
    for n in st.names.values() {
        if seen.insert(Arc::as_ptr(n)) {
            total += lock(n).data.len() as u64;
        }
    }
    total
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
        DirOp::Rmdir(p) => {
            dirs.remove(p);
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
    knobs: Knobs,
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
        faults: Vec::new(),
        faults_fired: 0,
        short_writes: None,
        knobs,
        in_flight: None,
        full_rejections: 0,
    }
}

/// Keeps a random prefix of the write `(off, len)` of `n`, the last one
/// handed over (slice 030, G6).
fn cut_in_flight(n: &mut Node, off: u64, len: u64, rng: &mut SimRng) {
    let keep = rng.below(len + 1);
    let end = (off + keep) as usize;
    if n.data.len() as u64 != off + len || end < n.durable_len {
        // Not the file's last write, or already synced: nothing in flight.
        return;
    }
    n.data.truncate(end);
    if let Some(i) = n.pending.iter().position(|&w| w == (off, len)) {
        if keep == 0 {
            n.pending.remove(i);
        } else {
            n.pending[i] = (off, keep);
        }
    }
}

/// After a process crash: everything stays visible, and everything pending
/// (appends, lost ranges, directory operations) stays pending. Nodes are
/// copied so that the image is independent of the crashed file system.
///
/// With partial process writes on (slice 030) and an `rng`, the write a
/// power cut struck keeps only a random prefix.
fn process_image(st: &State, rng: Option<&mut SimRng>) -> State {
    let mut in_flight = None;
    if st.knobs.partial_process_writes
        && let (Some((node, off, len)), Some(rng)) = (&st.in_flight, rng)
    {
        let mut n = lock(node).clone();
        cut_in_flight(&mut n, *off, *len, rng);
        in_flight = Some((Arc::as_ptr(node), n));
    }
    let mut copies: BTreeMap<*const Mutex<Node>, NodeRef> = BTreeMap::new();
    let mut copy = |n: &NodeRef| -> NodeRef {
        copies
            .entry(Arc::as_ptr(n))
            .or_insert_with(|| match &in_flight {
                Some((p, cut)) if *p == Arc::as_ptr(n) => Arc::new(Mutex::new(cut.clone())),
                _ => Arc::new(Mutex::new(lock(n).clone())),
            })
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
                    DirOp::Rmdir(p) => DirOp::Rmdir(p.clone()),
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
        st.knobs,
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
                let data = power_loss_data(&lock(&node), rng, st.knobs.zero_extend);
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
        st.knobs,
    )
}

/// The bytes of `n` after a power loss. With `zero_extend` (slice 030, G5)
/// the size may also reach the end of one pending or lost write, the bytes
/// that did not survive reading as zeros.
fn power_loss_data(n: &Node, rng: &mut SimRng, zero_extend: bool) -> Data {
    let mut out = n.data.prefix(n.durable_len);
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
    if zero_extend {
        let writes: Vec<(u64, u64)> = n.pending.iter().chain(&n.lost).copied().collect();
        if !writes.is_empty() {
            let i = rng.below(writes.len() as u64 + 1) as usize;
            if let Some(&(off, len)) = writes.get(i) {
                let end = (off + len) as usize;
                out.resize_zeros(end);
            }
        }
    }
    // What a failed sync dropped never reaches the disk.
    for &(off, len) in &n.lost {
        out.zero(off as usize, (off + len) as usize);
    }
    out
}

fn write_at(out: &mut Data, src: &Data, lo: u64, hi: u64) {
    out.copy_from(src, lo as usize, hi as usize);
}

/// A writer. `buf` holds the bytes still in the process (state 1 of the
/// [`WritableFile`] contract); the node holds what was handed to the OS.
#[derive(Debug)]
struct SimWritable {
    fs: SimFs,
    node: NodeRef,
    /// Slice 032: runs, as the node's bytes are (see [`Data`]), so that a
    /// large append of zeros is never copied.
    buf: Data,
    /// The name it was created under (for [`SimFs::fail_next`]).
    path: PathBuf,
}

/// Hands `buf` to the OS as one pending write of `node`. The caller holds
/// the state lock and has ticked, so that the tick and the hand-over are one
/// step.
fn hand_over(node: &NodeRef, buf: &mut Data) -> Option<(u64, u64)> {
    if buf.is_empty() {
        return None;
    }
    let mut n = lock(node);
    let off = n.data.len() as u64;
    let len = buf.len() as u64;
    n.data.append(buf);
    n.pending.push((off, len));
    Some((off, len))
}

impl SimWritable {
    /// The hand-over of a `flush` or `sync`, with its tick; a cut that
    /// strikes it leaves it in flight (slice 030, G6).
    fn hand_over_ticked(&mut self, st: &mut State) -> io::Result<()> {
        let (handed, r) = SimFs::tick_hand_over(st);
        if handed {
            let w = hand_over(&self.node, &mut self.buf);
            if r.is_err() {
                st.in_flight = w.map(|(off, len)| (Arc::clone(&self.node), off, len));
            }
        }
        r
    }

    /// A failed write of `self.buf`: a short prefix (or nothing) is handed
    /// over, the rest dropped.
    fn fail_write(&mut self, st: &mut State, e: io::Error) -> io::Result<()> {
        let keep = SimFs::short_len(st, self.buf.len());
        // Slice 032: a short write never goes past the capacity.
        let keep = SimFs::room(st).map_or(keep, |r| keep.min(r as usize));
        self.buf.truncate(keep);
        hand_over(&self.node, &mut self.buf);
        self.buf.clear();
        Err(e)
    }

    /// Slice 032: the error of a hand-over of `self.buf` that would go past
    /// the capacity, counted; `None` if it fits.
    fn over_capacity(&self, st: &mut State) -> Option<io::Error> {
        let room = SimFs::room(st)?;
        if self.buf.len() as u64 <= room {
            return None;
        }
        Some(SimFs::no_space(st, "write to", &self.path))
    }

    /// Slice 032: a hand-over the capacity failed: with short writes on,
    /// what fits is handed over; the rest of the process buffer is dropped.
    fn fail_full(&mut self, st: &mut State, e: io::Error) -> io::Result<()> {
        let keep = if st.short_writes.is_some() {
            SimFs::room(st).unwrap_or(0) as usize
        } else {
            0
        };
        self.buf.truncate(keep);
        hand_over(&self.node, &mut self.buf);
        self.buf.clear();
        Err(e)
    }
}

impl WritableFile for SimWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let mut st = lock(&self.fs.state);
        SimFs::tick(&mut st)?;
        let path = self.path.clone();
        if let Some(e) = SimFs::take_fault(&mut st, SimOp::Append, &[&path]) {
            if st.short_writes.is_none() {
                return Err(e);
            }
            self.buf.extend_from_slice(data);
            let keep = SimFs::short_len(&mut st, self.buf.len());
            // Slice 032: a short write never goes past the capacity.
            let keep = SimFs::room(&st).map_or(keep, |r| keep.min(r as usize));
            self.buf.truncate(keep);
            hand_over(&self.node, &mut self.buf);
            return Err(e);
        }
        // Slice 032: the capacity, counting what this writer still holds.
        if let Some(room) = SimFs::room(&st)
            && (self.buf.len() + data.len()) as u64 > room
        {
            let e = SimFs::no_space(&mut st, "append to", &path);
            if st.short_writes.is_some() {
                // A `write(2)` that filled the disk, then failed.
                self.buf.extend_from_slice(data);
                self.buf.truncate(room as usize);
                hand_over(&self.node, &mut self.buf);
                self.buf.clear();
            }
            return Err(e);
        }
        self.buf.extend_from_slice(data);
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let fs = self.fs.clone();
        let mut st = lock(&fs.state);
        if !st.powered_off && st.ops_left != Some(0) {
            let path = self.path.clone();
            if let Some(e) = SimFs::take_fault(&mut st, SimOp::Flush, &[&path]) {
                SimFs::tick(&mut st)?;
                return self.fail_write(&mut st, e);
            }
            // Slice 032: another writer may have filled the disk meanwhile.
            if let Some(e) = self.over_capacity(&mut st) {
                SimFs::tick(&mut st)?;
                return self.fail_full(&mut st, e);
            }
        }
        self.hand_over_ticked(&mut st)
    }

    fn sync(&mut self) -> io::Result<()> {
        let fs = self.fs.clone();
        let mut st = lock(&fs.state);
        // Slice 032: a hand-over past the capacity fails before the disk
        // flush, so no pending write is lost.
        if !self.buf.is_empty()
            && !st.powered_off
            && st.ops_left != Some(0)
            && let Some(e) = self.over_capacity(&mut st)
        {
            SimFs::tick(&mut st)?;
            return self.fail_full(&mut st, e);
        }
        self.hand_over_ticked(&mut st)?;
        let path = self.path.clone();
        if let Some(e) = SimFs::take_fault(&mut st, SimOp::Sync, &[&path]) {
            let _ = lock(&self.node).sync(true);
            return Err(e);
        }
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
    /// The name it was opened under (for [`SimFs::fail_next`]).
    path: PathBuf,
}

impl ReadableFile for SimReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.fs.check_op(SimOp::Read, &[&self.path])?;
        let n = lock(&self.node);
        let lo = usize::try_from(offset).map_err(io::Error::other)?;
        lo.checked_add(buf.len())
            .filter(|&h| h <= n.data.len())
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        n.data.read(lo, buf);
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
        if let Some(e) = SimFs::take_fault(&mut st, SimOp::CreateDir, &[path]) {
            return Err(e);
        }
        // Not counted as a mutating operation by default: the engine creates
        // its directories once, before the work a power cut is aimed at.
        // With `set_count_create_dir` (slice 030, G9) each new directory is
        // one, so a cut can land between two. Each new directory is a
        // pending entry in its parent; a root is durable.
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
            SimFs::make_dir(&mut st, d)?;
        }
        Ok(())
    }

    fn create_dir(&self, path: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        if st.powered_off {
            return Err(power_lost());
        }
        if let Some(e) = SimFs::take_fault(&mut st, SimOp::CreateDir, &[path]) {
            return Err(e);
        }
        if st.dirs.contains(path) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{}", path.display()),
            ));
        }
        let up = parent(path);
        if !is_root(path) && !st.dirs.contains(&up) {
            // A root exists implicitly, as `create_dir_all` treats it.
            if !is_root(&up) {
                return Err(not_found(&up));
            }
            SimFs::make_dir(&mut st, up)?;
        }
        SimFs::make_dir(&mut st, path.to_path_buf())
    }

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let mut st = lock(&self.state);
        SimFs::tick_op(&mut st, SimOp::Create, &[path])?;
        if st.names.contains_key(path) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{}", path.display()),
            ));
        }
        if !st.dirs.contains(&parent(path)) {
            return Err(not_found(&parent(path)));
        }
        SimFs::check_held(&mut st, 0, "create", path)?;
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
            buf: Data::default(),
            path: path.to_path_buf(),
        }))
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.check_op(SimOp::Open, &[path])?;
        let st = lock(&self.state);
        let node = st.names.get(path).cloned().ok_or_else(|| not_found(path))?;
        Ok(Arc::new(SimReadable {
            fs: self.clone(),
            node,
            path: path.to_path_buf(),
        }))
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        SimFs::tick_op(&mut st, SimOp::Rename, &[from, to])?;
        if st.knobs.capacity.is_some() {
            // Slice 032: a rename over a file frees that file's bytes.
            let src = st.names.get(from).cloned().ok_or_else(|| not_found(from))?;
            let freed = match st.names.get(to) {
                Some(t) if !Arc::ptr_eq(t, &src) => lock(t).data.len() as u64,
                _ => 0,
            };
            SimFs::check_held(&mut st, freed, "rename to", to)?;
        }
        let node = st.names.remove(from).ok_or_else(|| not_found(from))?;
        st.names.insert(to.to_path_buf(), node);
        // Logged against the target directory, as one atomic operation. The
        // engine renames within one directory, except open's moves into
        // `lost/` (slice 026), which sync the target, then the source.
        SimFs::log_dir_op(
            &mut st,
            parent(to),
            DirOp::Rename(from.to_path_buf(), to.to_path_buf()),
        );
        Ok(())
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        SimFs::tick_op(&mut st, SimOp::Remove, &[path])?;
        st.names.remove(path).ok_or_else(|| not_found(path))?;
        SimFs::log_dir_op(&mut st, parent(path), DirOp::Remove(path.to_path_buf()));
        Ok(())
    }

    /// A mutating operation, faulted as [`SimOp::Remove`]. Pending in the
    /// parent until it is synced, like `create_dir`.
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        SimFs::tick_op(&mut st, SimOp::Remove, &[path])?;
        if !st.dirs.contains(path) {
            return Err(not_found(path));
        }
        let inside = |q: &PathBuf| q.parent() == Some(path);
        if st.names.keys().any(inside) || st.dirs.iter().any(inside) {
            return Err(io::Error::new(
                io::ErrorKind::DirectoryNotEmpty,
                format!("{}", path.display()),
            ));
        }
        st.dirs.remove(path);
        if !is_root(path) {
            SimFs::log_dir_op(&mut st, parent(path), DirOp::Rmdir(path.to_path_buf()));
        }
        Ok(())
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.check_op(SimOp::List, &[dir])?;
        let st = lock(&self.state);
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
        if let Some(e) = SimFs::take_fault(&mut st, SimOp::SyncDir, &[dir]) {
            // Slice 030: the pending operations are dropped, never durable.
            st.dir_log.remove(dir);
            return Err(e);
        }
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
        if let Some(e) = SimFs::take_fault(&mut st, SimOp::SyncFile, &[path]) {
            let _ = lock(&node).sync(true);
            return Err(e);
        }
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

    /// Slice 032 (ruling 5): as [`Fs::lock`]; `SimFs` creates no lock
    /// file, so there is none to require.
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        Fs::lock(self, path)
    }
}

/// Slice 032 (maintainer ruling 1): a file's bytes, kept as runs of
/// literal bytes and runs of zeros, so that the engine's `RESERVE` file (and
/// a test's filler) holds no memory: a hand-over of at least [`ZERO_RUN`]
/// bytes that are all zero becomes a run of zeros. Every operation sees the
/// same bytes a flat buffer would hold; only the memory differs.
mod data {
    /// The shortest hand-over kept as a run of zeros. Shorter zero writes
    /// stay literal, so a file of small records stays one run.
    pub(super) const ZERO_RUN: usize = 4096;

    #[derive(Debug, Clone)]
    enum Run {
        Bytes(Vec<u8>),
        Zeros(usize),
    }

    impl Run {
        fn len(&self) -> usize {
            match self {
                Run::Bytes(b) => b.len(),
                Run::Zeros(n) => *n,
            }
        }
    }

    /// Whether `b` is all zero: compared a page at a time against a page of
    /// zeros (`memcmp`, fast in an unoptimised build too).
    fn all_zero(b: &[u8]) -> bool {
        static ZEROS: [u8; ZERO_RUN] = [0; ZERO_RUN];
        b.chunks(ZERO_RUN).all(|c| c == &ZEROS[..c.len()])
    }

    /// See the module docs.
    #[derive(Debug, Clone, Default)]
    pub(super) struct Data {
        runs: Vec<Run>,
        len: usize,
        /// An empty buffer kept for the next run of literal bytes, so that
        /// a writer's buffer keeps its allocation across hand-overs.
        spare: Vec<u8>,
    }

    impl Data {
        pub(super) fn len(&self) -> usize {
            self.len
        }

        pub(super) fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub(super) fn clear(&mut self) {
            for run in self.runs.drain(..) {
                if let Run::Bytes(mut v) = run
                    && v.capacity() > self.spare.capacity()
                {
                    v.clear();
                    self.spare = v;
                }
            }
            self.len = 0;
        }

        /// Appends every byte of `other`, then clears it (keeping its
        /// buffer for reuse).
        pub(super) fn append(&mut self, other: &mut Data) {
            for run in &other.runs {
                match run {
                    Run::Bytes(v) => self.extend_bytes(v),
                    Run::Zeros(n) => self.push(Run::Zeros(*n)),
                }
            }
            other.clear();
        }

        fn push(&mut self, run: Run) {
            let n = run.len();
            if n == 0 {
                return;
            }
            match (self.runs.last_mut(), run) {
                (Some(Run::Zeros(z)), Run::Zeros(m)) => *z += m,
                (Some(Run::Bytes(b)), Run::Bytes(c)) => b.extend_from_slice(&c),
                (_, run) => self.runs.push(run),
            }
            self.len += n;
        }

        /// Appends `b`.
        pub(super) fn extend_from_slice(&mut self, b: &[u8]) {
            if b.len() >= ZERO_RUN && all_zero(b) {
                self.push(Run::Zeros(b.len()));
                return;
            }
            self.extend_bytes(b);
        }

        /// Extends with zeros to `end` bytes; a longer file is unchanged.
        pub(super) fn resize_zeros(&mut self, end: usize) {
            if end > self.len {
                self.push(Run::Zeros(end - self.len));
            }
        }

        /// Cuts the file to `end` bytes; a shorter file is unchanged.
        pub(super) fn truncate(&mut self, end: usize) {
            if end >= self.len {
                return;
            }
            let mut at = 0;
            let mut keep = 0;
            for run in &mut self.runs {
                let n = run.len();
                if at + n <= end {
                    at += n;
                    keep += 1;
                    continue;
                }
                let cut = end - at;
                if cut > 0 {
                    match run {
                        Run::Bytes(b) => b.truncate(cut),
                        Run::Zeros(z) => *z = cut,
                    }
                    keep += 1;
                }
                break;
            }
            self.runs.truncate(keep);
            self.len = end;
        }

        /// The first `end` bytes (at most the whole file), as a new file.
        pub(super) fn prefix(&self, end: usize) -> Data {
            self.range(0, end.min(self.len))
        }

        /// Bytes `[lo, hi)`, which must be within the file, as a new file.
        fn range(&self, lo: usize, hi: usize) -> Data {
            let mut out = Data::default();
            let mut at = 0;
            for run in &self.runs {
                let n = run.len();
                let (a, b) = (lo.max(at), hi.min(at + n));
                if a < b {
                    match run {
                        Run::Bytes(v) => out.push(Run::Bytes(v[a - at..b - at].to_vec())),
                        Run::Zeros(_) => out.push(Run::Zeros(b - a)),
                    }
                }
                at += n;
                if at >= hi {
                    break;
                }
            }
            out
        }

        /// Fills `out` from offset `lo`; `lo + out.len()` must be within the
        /// file.
        pub(super) fn read(&self, lo: usize, out: &mut [u8]) {
            let hi = lo + out.len();
            let mut at = 0;
            for run in &self.runs {
                let n = run.len();
                let (a, b) = (lo.max(at), hi.min(at + n));
                if a < b {
                    let dst = &mut out[a - lo..b - lo];
                    match run {
                        Run::Bytes(v) => dst.copy_from_slice(&v[a - at..b - at]),
                        Run::Zeros(_) => dst.fill(0),
                    }
                }
                at += n;
                if at >= hi {
                    break;
                }
            }
        }

        /// Replaces bytes `[lo, lo + src.len)` with `src`, first extending
        /// the file with zeros to `lo` if it is shorter.
        fn overwrite(&mut self, lo: usize, src: Data) {
            self.resize_zeros(lo);
            let hi = lo + src.len;
            // In place, when the range lies inside one run of literal bytes.
            let mut at = 0;
            for run in &mut self.runs {
                let n = run.len();
                if lo >= at && hi <= at + n {
                    if let Run::Bytes(v) = run {
                        src.read(0, &mut v[lo - at..hi - at]);
                        return;
                    }
                    break;
                }
                if at + n > lo {
                    break;
                }
                at += n;
            }
            let tail = if hi < self.len {
                self.range(hi, self.len)
            } else {
                Data::default()
            };
            self.truncate(lo);
            for run in src.runs.into_iter().chain(tail.runs) {
                self.push(run);
            }
        }

        /// Copies bytes `[lo, hi)` of `src` to the same offsets here,
        /// extending with zeros as needed (a pending write that survived a
        /// power loss).
        pub(super) fn copy_from(&mut self, src: &Data, lo: usize, hi: usize) {
            if lo < self.len {
                self.overwrite(lo, src.range(lo, hi));
                return;
            }
            // Past the end (a power loss keeping the pending writes after
            // the durable prefix, a sector at a time): appended run by run,
            // with no new allocation for a run of zeros.
            self.resize_zeros(lo);
            let mut at = 0;
            for run in &src.runs {
                let n = run.len();
                let (a, b) = (lo.max(at), hi.min(at + n));
                if a < b {
                    match run {
                        Run::Bytes(v) => self.extend_bytes(&v[a - at..b - at]),
                        Run::Zeros(_) => self.push(Run::Zeros(b - a)),
                    }
                }
                at += n;
                if at >= hi {
                    break;
                }
            }
        }

        /// Appends `b` as literal bytes.
        fn extend_bytes(&mut self, b: &[u8]) {
            if b.is_empty() {
                return;
            }
            if let Some(Run::Bytes(v)) = self.runs.last_mut() {
                v.extend_from_slice(b);
            } else {
                let mut v = std::mem::take(&mut self.spare);
                v.extend_from_slice(b);
                self.runs.push(Run::Bytes(v));
            }
            self.len += b.len();
        }

        /// Zeros bytes `[lo, hi)`, clamped to the file.
        pub(super) fn zero(&mut self, lo: usize, hi: usize) {
            let hi = hi.min(self.len);
            if lo < hi {
                self.overwrite(
                    lo,
                    Data {
                        runs: vec![Run::Zeros(hi - lo)],
                        len: hi - lo,
                        spare: Vec::new(),
                    },
                );
            }
        }

        /// Flips the bits of `mask` in the byte at `off`, within the file.
        pub(super) fn xor(&mut self, off: usize, mask: u8) {
            let mut b = [0u8];
            self.read(off, &mut b);
            b[0] ^= mask;
            self.overwrite(
                off,
                Data {
                    runs: vec![Run::Bytes(b.to_vec())],
                    len: 1,
                    spare: Vec::new(),
                },
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A flat model of `d`.
        fn flat(d: &Data) -> Vec<u8> {
            let mut v = vec![0xAA; d.len()];
            d.read(0, &mut v);
            v
        }

        #[test]
        fn runs_read_as_the_flat_bytes() {
            let mut d = Data::default();
            let mut m = Vec::new();
            let z = vec![0u8; ZERO_RUN + 3];
            for (i, chunk) in [&b"abc"[..], &z, b"de", &z, &z, b"", &[0u8; 5]]
                .iter()
                .enumerate()
            {
                d.extend_from_slice(chunk);
                m.extend_from_slice(chunk);
                assert_eq!(flat(&d), m, "after append {i}");
            }
            assert_eq!(d.runs.len(), 5, "two zero runs merged");
            for lo in [0, 1, 3, 4, ZERO_RUN, ZERO_RUN + 5, m.len() - 1] {
                for len in [0, 1, 7, ZERO_RUN] {
                    let len = len.min(m.len() - lo);
                    let mut out = vec![0xFF; len];
                    d.read(lo, &mut out);
                    assert_eq!(out, m[lo..lo + len], "read {lo}+{len}");
                }
            }
            let p = d.prefix(ZERO_RUN + 4);
            assert_eq!(flat(&p), m[..ZERO_RUN + 4]);
            let mut t = d.clone();
            t.truncate(ZERO_RUN + 5);
            assert_eq!(flat(&t), m[..ZERO_RUN + 5]);
            t.resize_zeros(ZERO_RUN + 9);
            let mut mm = m[..ZERO_RUN + 5].to_vec();
            mm.resize(ZERO_RUN + 9, 0);
            assert_eq!(flat(&t), mm);
        }

        #[test]
        fn overwrites_match_the_flat_model() {
            let mut d = Data::default();
            let mut m = Vec::new();
            d.extend_from_slice(b"0123456789");
            m.extend_from_slice(b"0123456789");
            d.extend_from_slice(&[0u8; ZERO_RUN]);
            m.extend_from_slice(&[0u8; ZERO_RUN]);
            d.extend_from_slice(b"tail");
            m.extend_from_slice(b"tail");
            let src = d.clone();
            // Copy into a shorter prefix, past its end.
            let mut p = d.prefix(4);
            let mut pm = m[..4].to_vec();
            p.copy_from(&src, 8, ZERO_RUN + 12);
            pm.resize(ZERO_RUN + 12, 0);
            pm[8..ZERO_RUN + 12].copy_from_slice(&m[8..ZERO_RUN + 12]);
            assert_eq!(flat(&p), pm);
            // Zero a range across runs, clamped.
            d.zero(5, ZERO_RUN + 12);
            m[5..ZERO_RUN + 12].fill(0);
            assert_eq!(flat(&d), m);
            d.zero(ZERO_RUN + 13, 1 << 30);
            let n = m.len();
            m[ZERO_RUN + 13..n].fill(0);
            assert_eq!(flat(&d), m);
            // A bit flip inside a zero run and inside literal bytes.
            d.xor(100, 0x10);
            m[100] ^= 0x10;
            d.xor(1, 0x01);
            m[1] ^= 0x01;
            assert_eq!(flat(&d), m);
            assert_eq!(d.len(), m.len());
        }

        /// Differential: random operations on `Data` and on a flat buffer
        /// read the same bytes.
        #[test]
        fn random_operations_match_the_flat_model() {
            use super::super::SimRng;
            for seed in 0..200u64 {
                let mut rng = SimRng::new(seed);
                let mut d = Data::default();
                let mut m: Vec<u8> = Vec::new();
                for step in 0..60 {
                    let len = m.len();
                    match rng.below(8) {
                        0 | 1 => {
                            let n = match rng.below(3) {
                                0 => rng.below(16) as usize,
                                1 => ZERO_RUN + rng.below(100) as usize,
                                _ => rng.below(3 * ZERO_RUN as u64) as usize,
                            };
                            let b: Vec<u8> = if rng.chance(1, 2) {
                                vec![0; n]
                            } else {
                                (0..n).map(|_| rng.below(3) as u8).collect()
                            };
                            d.extend_from_slice(&b);
                            m.extend_from_slice(&b);
                        }
                        2 => {
                            let end = rng.below(len as u64 + 10) as usize;
                            d.truncate(end);
                            m.truncate(end.min(len));
                        }
                        3 => {
                            let end = rng.below(len as u64 + 2 * ZERO_RUN as u64) as usize;
                            d.resize_zeros(end);
                            if end > len {
                                m.resize(end, 0);
                            }
                        }
                        4 if len > 0 => {
                            let lo = rng.below(len as u64) as usize;
                            let hi = lo + rng.below((len - lo) as u64 + 1) as usize;
                            let src = d.clone();
                            let srcm = m.clone();
                            let at = rng.below(lo as u64 + 1) as usize;
                            let mut p = src.prefix(at);
                            let mut pm = srcm[..at].to_vec();
                            p.copy_from(&src, lo, hi);
                            if pm.len() < hi {
                                pm.resize(hi, 0);
                            }
                            pm[lo..hi].copy_from_slice(&srcm[lo..hi]);
                            assert_eq!(flat(&p), pm, "seed {seed} step {step}: copy_from");
                            d = p;
                            m = pm;
                        }
                        5 if len > 0 => {
                            let lo = rng.below(len as u64) as usize;
                            let hi = lo + rng.below(2 * (len - lo) as u64 + 1) as usize;
                            d.zero(lo, hi);
                            m[lo..hi.min(len)].fill(0);
                        }
                        6 if len > 0 => {
                            let off = rng.below(len as u64) as usize;
                            let mask = 1u8 << rng.below(8);
                            d.xor(off, mask);
                            m[off] ^= mask;
                        }
                        _ => {
                            let end = rng.below(len as u64 + 1) as usize;
                            let p = d.prefix(end);
                            assert_eq!(flat(&p), m[..end], "seed {seed} step {step}: prefix");
                        }
                    }
                    assert_eq!(d.len(), m.len(), "seed {seed} step {step}: len");
                    assert_eq!(flat(&d), m, "seed {seed} step {step}");
                }
            }
        }
    }
}

use data::Data;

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

    /// Slice 030 review round 3: `create_dir` makes one directory, whose
    /// parent exists, pending in it like `create_dir_all`'s, and reports a
    /// directory already there as `AlreadyExists`.
    #[test]
    fn create_dir_makes_one_directory_and_reports_existing_ones() {
        let fs = SimFs::new();
        fs.create_dir(Path::new("/a")).unwrap();
        let e = fs.create_dir(Path::new("/a")).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::AlreadyExists);
        let e = fs.create_dir(Path::new("/a/x/y")).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::NotFound);
        assert!(!fs.exists(Path::new("/a/x")));
        // Pending until its parent is synced.
        let setup = |sync_parent: bool| {
            let fs = SimFs::new();
            fs.create_dir(Path::new("/a")).unwrap();
            fs.create_dir(Path::new("/a/b")).unwrap();
            fs.sync_dir(Path::new("/")).unwrap();
            if sync_parent {
                fs.sync_dir(Path::new("/a")).unwrap();
            }
            fs
        };
        let imgs = power_losses(&setup(false), 64, 7);
        assert!(imgs.iter().all(|i| i.exists(Path::new("/a"))));
        assert!(imgs.iter().any(|i| !i.exists(Path::new("/a/b"))));
        let imgs = power_losses(&setup(true), 64, 8);
        assert!(imgs.iter().all(|i| i.exists(Path::new("/a/b"))));
    }

    /// Slice 030 review round 4: `remove_dir` removes only an empty
    /// directory, and the removal is pending in its parent until synced.
    #[test]
    fn remove_dir_removes_an_empty_directory_pending_in_its_parent() {
        let fs = SimFs::new();
        assert_eq!(
            fs.remove_dir(Path::new("/x")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        fs.create_dir_all(Path::new("/a/b")).unwrap();
        assert_eq!(
            fs.remove_dir(Path::new("/a")).unwrap_err().kind(),
            io::ErrorKind::DirectoryNotEmpty
        );
        fs.create(Path::new("/a/b/f")).unwrap();
        assert_eq!(
            fs.remove_dir(Path::new("/a/b")).unwrap_err().kind(),
            io::ErrorKind::DirectoryNotEmpty
        );
        fs.remove(Path::new("/a/b/f")).unwrap();
        fs.remove_dir(Path::new("/a/b")).unwrap();
        assert!(!fs.exists(Path::new("/a/b")) && fs.exists(Path::new("/a")));

        let setup = |sync_parent: bool| {
            let fs = SimFs::new();
            fs.create_dir_all(Path::new("/a/b")).unwrap();
            fs.sync_dir(Path::new("/")).unwrap();
            fs.sync_dir(Path::new("/a")).unwrap();
            fs.remove_dir(Path::new("/a/b")).unwrap();
            if sync_parent {
                fs.sync_dir(Path::new("/a")).unwrap();
            }
            fs
        };
        let imgs = power_losses(&setup(false), 64, 9);
        assert!(imgs.iter().any(|i| i.exists(Path::new("/a/b"))));
        let imgs = power_losses(&setup(true), 64, 10);
        assert!(imgs.iter().all(|i| !i.exists(Path::new("/a/b"))));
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

    // -- slice 030 --------------------------------------------------------

    fn any(_: &Path) -> bool {
        true
    }

    /// A file `/db/x` whose entry is durable, holding `synced` (synced).
    fn durable_file(synced: &[u8]) -> (SimFs, Box<dyn WritableFile>) {
        let fs = durable_db();
        let mut f = fs.create(Path::new("/db/x")).unwrap();
        fs.sync_dir(Path::new("/db")).unwrap();
        f.append(synced).unwrap();
        f.sync().unwrap();
        (fs, f)
    }

    /// G2: a targeted fault fails only matching operations, `count` times,
    /// with the given kind, and the file system keeps running.
    #[test]
    fn fail_next_fails_matching_ops_only_then_disarms() {
        let fs = durable_db();
        let tbl = |p: &Path| p.extension().is_some_and(|e| e == "gtb");
        fs.fail_next(SimOp::Create, tbl, io::ErrorKind::StorageFull, 2);
        let e = fs.create(Path::new("/db/1.gtb")).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::StorageFull);
        assert!(
            !fs.exists(Path::new("/db/1.gtb")),
            "a failed create created"
        );
        fs.create(Path::new("/db/1.log")).unwrap();
        assert!(fs.create(Path::new("/db/2.gtb")).is_err());
        fs.create(Path::new("/db/3.gtb")).unwrap();
        assert_eq!(fs.faults_fired(), 2);
        assert!(!fs.is_powered_off());

        fs.fail_next(SimOp::Remove, any, io::ErrorKind::Other, 1);
        assert!(fs.remove(Path::new("/db/3.gtb")).is_err());
        assert!(fs.exists(Path::new("/db/3.gtb")));
        fs.remove(Path::new("/db/3.gtb")).unwrap();

        fs.fail_next(SimOp::Rename, |p| p.ends_with("y"), io::ErrorKind::Other, 1);
        assert!(
            fs.rename(Path::new("/db/1.log"), Path::new("/db/y"))
                .is_err()
        );
        assert!(fs.exists(Path::new("/db/1.log")) && !fs.exists(Path::new("/db/y")));
        fs.rename(Path::new("/db/1.log"), Path::new("/db/y"))
            .unwrap();

        fs.fail_next(SimOp::List, any, io::ErrorKind::Other, 1);
        assert!(fs.list(Path::new("/db")).is_err());
        assert_eq!(fs.list(Path::new("/db")).unwrap(), vec!["y".to_owned()]);

        fs.fail_next(SimOp::Open, any, io::ErrorKind::Other, 1);
        assert!(fs.open(Path::new("/db/y")).is_err());
        let r = fs.open(Path::new("/db/y")).unwrap();
        fs.fail_next(SimOp::Read, any, io::ErrorKind::Other, 1);
        let mut b = [0u8; 0];
        assert!(r.read_exact_at(0, &mut b).is_err());
        r.read_exact_at(0, &mut b).unwrap();

        fs.fail_next(SimOp::CreateDir, any, io::ErrorKind::Other, 1);
        assert!(fs.create_dir_all(Path::new("/db/sub")).is_err());
        assert!(!fs.exists(Path::new("/db/sub")));
        fs.create_dir_all(Path::new("/db/sub")).unwrap();

        fs.fail_next(SimOp::Create, any, io::ErrorKind::Other, 5);
        fs.clear_faults();
        fs.create(Path::new("/db/z")).unwrap();
    }

    /// G2: a failed writer or path sync loses the pending writes for good,
    /// as `set_fail_syncs` does; the next sync of the same file succeeds.
    #[test]
    fn failed_sync_by_fault_loses_pending_writes() {
        for by_path in [false, true] {
            let (fs, mut f) = durable_file(b"hello");
            f.append(b" world").unwrap();
            let op = if by_path {
                SimOp::SyncFile
            } else {
                SimOp::Sync
            };
            fs.fail_next(op, any, io::ErrorKind::Other, 1);
            if by_path {
                f.flush().unwrap();
                assert!(fs.sync_file(Path::new("/db/x")).is_err());
            } else {
                assert!(f.sync().is_err());
            }
            f.append(b"!").unwrap();
            f.sync().unwrap();
            assert_eq!(fs.read_all(Path::new("/db/x")).unwrap(), b"hello world!");
            for i in power_losses(&fs, 16, 20) {
                assert_eq!(
                    i.read_all(Path::new("/db/x")).unwrap(),
                    b"hello\0\0\0\0\0\0!"
                );
            }
        }
    }

    /// G2: a failed append or flush hands over nothing by default, and a
    /// random strict prefix with short writes on; the process buffer is
    /// dropped either way after a failed flush.
    #[test]
    fn failed_writes_hand_over_nothing_or_a_short_prefix() {
        let p = Path::new("/db/x");
        // Default: nothing handed over.
        let (fs, mut f) = durable_file(b"ab");
        fs.fail_next(SimOp::Append, any, io::ErrorKind::StorageFull, 1);
        assert_eq!(
            f.append(b"cdef").unwrap_err().kind(),
            io::ErrorKind::StorageFull
        );
        f.flush().unwrap();
        assert_eq!(fs.read_all(p).unwrap(), b"ab");
        f.append(b"gh").unwrap();
        fs.fail_next(SimOp::Flush, any, io::ErrorKind::Other, 1);
        assert!(f.flush().is_err());
        assert_eq!(fs.read_all(p).unwrap(), b"ab");
        f.sync().unwrap();
        assert_eq!(
            fs.read_all(p).unwrap(),
            b"ab",
            "a failed flush's bytes came back"
        );

        // Short writes: a strict prefix, of every length over the seeds.
        let mut seen = BTreeSet::new();
        for seed in 0..64 {
            let (fs, mut f) = durable_file(b"ab");
            fs.set_short_writes(Some(seed));
            f.append(b"cd").unwrap();
            fs.fail_next(SimOp::Append, any, io::ErrorKind::Other, 1);
            assert!(f.append(b"efgh").is_err());
            f.flush().unwrap();
            let got = fs.read_all(p).unwrap();
            assert!(b"abcdefgh".starts_with(&got) && got.len() < 8, "{got:?}");
            seen.insert(got.len());

            let (fs, mut f) = durable_file(b"ab");
            fs.set_short_writes(Some(seed));
            f.append(b"cdef").unwrap();
            fs.fail_next(SimOp::Flush, any, io::ErrorKind::Other, 1);
            assert!(f.flush().is_err());
            f.sync().unwrap();
            let got = fs.read_all(p).unwrap();
            assert!(b"abcdef".starts_with(&got) && got.len() < 6, "{got:?}");
        }
        assert_eq!(seen, (2..8).collect(), "short append lengths");
    }

    /// G2: a failed `sync_dir` drops the directory's pending operations: a
    /// later successful sync does not make them durable.
    #[test]
    fn failed_sync_dir_drops_pending_entries() {
        let fs = durable_db();
        let mut f = fs.create(Path::new("/db/x")).unwrap();
        f.append(b"x").unwrap();
        f.sync().unwrap();
        fs.fail_next(SimOp::SyncDir, any, io::ErrorKind::Other, 1);
        assert!(fs.sync_dir(Path::new("/db")).is_err());
        fs.sync_dir(Path::new("/db")).unwrap();
        assert!(
            fs.exists(Path::new("/db/x")),
            "still visible before a crash"
        );
        for i in power_losses(&fs, 8, 21) {
            assert!(!i.exists(Path::new("/db/x")));
        }
    }

    /// A faulted mutating op is still counted, and a scheduled cut strikes
    /// before any fault.
    #[test]
    fn faults_count_as_ops_and_cuts_win() {
        let fs = durable_db();
        let before = fs.mutating_ops();
        fs.fail_next(SimOp::Create, any, io::ErrorKind::Other, 1);
        assert!(fs.create(Path::new("/db/a")).is_err());
        assert_eq!(fs.mutating_ops(), before + 1);
        fs.fail_next(SimOp::Create, any, io::ErrorKind::Other, 1);
        fs.cut_power_after(0);
        assert!(fs.create(Path::new("/db/a")).is_err());
        assert!(fs.is_powered_off());
        assert_eq!(fs.faults_fired(), 1, "the cut struck first");
    }

    /// G5: with zero extension, a power loss may leave a file as long as a
    /// pending write's end, zeros where no data survived; without it, a
    /// file is never longer than its surviving data.
    #[test]
    fn zero_extension_is_opt_in_and_reads_zeros() {
        let p = Path::new("/db/x");
        let (fs, mut f) = durable_file(b"abc");
        f.append(&[9u8; 1000]).unwrap();
        f.flush().unwrap();
        for i in power_losses(&fs, 64, 22) {
            let b = i.read_all(p).unwrap();
            assert!(b.starts_with(b"abc"));
            // Off: the file ends in a survived (nonzero) sector.
            assert!(b.len() == 3 || b.last() == Some(&9), "{}", b.len());
        }
        let (fs, mut f) = durable_file(b"abc");
        fs.set_zero_extend(true);
        f.append(&[9u8; 1000]).unwrap();
        f.flush().unwrap();
        // Carried over to a fork.
        let img = fs.fork();
        let mut extended_zeros = false;
        for i in power_losses(&img, 64, 23) {
            let b = i.read_all(p).unwrap();
            assert!(b.starts_with(b"abc"));
            assert!(b.len() <= 1003);
            assert!(b[3..].iter().all(|&x| x == 0 || x == 9));
            extended_zeros |= b.len() == 1003 && b[3..].iter().all(|&x| x == 0);
        }
        assert!(extended_zeros, "no image extended the file with zeros only");
    }

    /// G6: with partial process writes, a process image keeps a random
    /// prefix of the hand-over a cut struck; without it, all of it.
    #[test]
    fn partial_process_writes_keep_a_prefix_of_the_struck_write() {
        let p = Path::new("/db/x");
        let run = |partial: bool, seed: u64| -> Vec<u8> {
            let (fs, mut f) = durable_file(b"abc");
            fs.set_partial_process_writes(partial);
            f.append(b"defghijk").unwrap();
            fs.cut_power_after(0);
            assert!(f.flush().is_err());
            let img = fs.crash(CrashKind::Process, &mut SimRng::new(seed));
            let b = img.read_all(p).unwrap();
            // A later power loss keeps the synced bytes, and the kept part
            // is still pending.
            for i in power_losses(&img, 4, seed) {
                let c = i.read_all(p).unwrap();
                assert!(c.starts_with(b"abc") && c.len() <= b.len());
            }
            b
        };
        for seed in 0..16 {
            assert_eq!(run(false, seed), b"abcdefghijk");
        }
        let lens: BTreeSet<usize> = (0..64)
            .map(|seed| {
                let b = run(true, seed);
                assert!(b"abcdefghijk".starts_with(&b) && b.len() >= 3);
                b.len()
            })
            .collect();
        assert!(lens.len() > 4, "prefix lengths seen: {lens:?}");
        assert!(lens.iter().any(|&l| l < 11), "{lens:?}");
    }

    /// G6: a process crash with no write in flight keeps everything, even
    /// with partial process writes on.
    #[test]
    fn partial_process_writes_need_a_struck_write() {
        let (fs, mut f) = durable_file(b"abc");
        fs.set_partial_process_writes(true);
        f.append(b"def").unwrap();
        f.flush().unwrap();
        for seed in 0..16 {
            let img = fs.fork().crash(CrashKind::Process, &mut SimRng::new(seed));
            assert_eq!(img.read_all(Path::new("/db/x")).unwrap(), b"abcdef");
        }
    }

    /// G8: rot flips one bit inside a synced range only, survives later
    /// power losses, and changes no operation count.
    #[test]
    fn rot_flips_one_synced_bit() {
        let (fs, mut f) = durable_file(&[0u8; 100]);
        f.append(&[0u8; 50]).unwrap();
        f.flush().unwrap();
        let mut rng = SimRng::new(24);
        assert!(fs.rot(&mut rng, |p| p.ends_with("none")).is_none());
        let before = fs.mutating_ops();
        let r = fs.rot(&mut rng, any).unwrap();
        assert_eq!(fs.mutating_ops(), before);
        assert_eq!(r.path, Path::new("/db/x"));
        assert!(r.offset < 100 && r.mask.count_ones() == 1);
        let b = fs.read_all(&r.path).unwrap();
        assert_eq!(b[r.offset as usize], r.mask);
        assert_eq!(b.iter().filter(|&&x| x != 0).count(), 1);
        for i in power_losses(&fs, 8, 25) {
            assert_eq!(i.read_all(&r.path).unwrap()[r.offset as usize], r.mask);
        }
    }

    /// G9: with counting on, each new directory is a mutating op and a cut
    /// can land between two; off, `create_dir_all` counts nothing.
    #[test]
    fn create_dir_all_counts_when_asked() {
        let fs = SimFs::new();
        fs.create_dir_all(Path::new("/a/b/c")).unwrap();
        assert_eq!(fs.mutating_ops(), 0);

        let fs = SimFs::new();
        fs.set_count_create_dir(true);
        fs.create_dir_all(Path::new("/a/b/c")).unwrap();
        let n = fs.mutating_ops();
        assert!(n >= 3, "{n}");
        fs.create_dir_all(Path::new("/a/b/c")).unwrap();
        assert_eq!(fs.mutating_ops(), n, "nothing new, nothing counted");

        let fs = SimFs::new();
        fs.set_count_create_dir(true);
        fs.create_dir_all(Path::new("/a")).unwrap();
        fs.cut_power_after(1);
        assert!(fs.create_dir_all(Path::new("/a/b/c")).is_err());
        assert!(fs.is_powered_off());
        let img = fs.fork();
        assert!(img.exists(Path::new("/a/b")) && !img.exists(Path::new("/a/b/c")));
        // Carried over to images.
        let before = img.mutating_ops();
        img.create_dir_all(Path::new("/a/b/c")).unwrap();
        assert_eq!(img.mutating_ops(), before + 1);
    }

    /// `fork` copies without powering off and without carrying faults.
    #[test]
    fn fork_leaves_the_original_running() {
        let (fs, mut f) = durable_file(b"abc");
        f.append(b"d").unwrap();
        f.flush().unwrap();
        fs.fail_next(SimOp::Open, any, io::ErrorKind::Other, 1);
        let img = fs.fork();
        assert!(!fs.is_powered_off());
        assert_eq!(img.read_all(Path::new("/db/x")).unwrap(), b"abcd");
        img.create(Path::new("/db/y")).unwrap();
        assert!(!fs.exists(Path::new("/db/y")), "the fork is independent");
        assert!(
            fs.open(Path::new("/db/x")).is_err(),
            "the fault stayed armed"
        );
    }

    /// Slice 032: `take_cut` removes a scheduled cut and returns what it
    /// had left; scheduling it again resumes the count.
    #[test]
    fn take_cut_pauses_a_scheduled_cut() {
        let fs = durable_db();
        assert_eq!(fs.take_cut(), None);
        fs.cut_power_after(2);
        let mut f = fs.create(Path::new("/db/x")).unwrap(); // 1 left
        let left = fs.take_cut();
        assert_eq!(left, Some(1));
        for _ in 0..5 {
            f.append(b"x").unwrap(); // not struck
        }
        fs.cut_power_after(left.unwrap());
        f.append(b"y").unwrap();
        assert!(f.append(b"z").is_err());
        assert!(fs.is_powered_off());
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

    // -- Slice 032: capacity ------------------------------------------------

    fn full(e: &io::Error) -> bool {
        e.kind() == io::ErrorKind::StorageFull
    }

    /// `used_bytes` counts every byte handed to the OS, durable or pending,
    /// of every named file, each file once; not bytes still in a writer.
    #[test]
    fn used_bytes_counts_handed_over_bytes_of_named_files() {
        let fs = durable_db();
        assert_eq!(fs.used_bytes(), 0);
        let mut a = fs.create(Path::new("/db/a")).unwrap();
        a.append(b"12345").unwrap();
        assert_eq!(fs.used_bytes(), 0, "bytes in the process are not held");
        a.flush().unwrap();
        assert_eq!(fs.used_bytes(), 5, "pending bytes are held");
        a.append(b"678").unwrap();
        a.sync().unwrap();
        assert_eq!(fs.used_bytes(), 8, "durable bytes are held");
        let mut b = fs.create(Path::new("/db/b")).unwrap();
        b.append(&[0u8; 100]).unwrap();
        b.flush().unwrap();
        assert_eq!(fs.used_bytes(), 108);
        // A rename moves the bytes; a rename over a file frees the target's.
        fs.rename(Path::new("/db/a"), Path::new("/db/c")).unwrap();
        assert_eq!(fs.used_bytes(), 108);
        fs.rename(Path::new("/db/c"), Path::new("/db/b")).unwrap();
        assert_eq!(fs.used_bytes(), 8);
        // A remove frees at once, durable or not.
        fs.remove(Path::new("/db/b")).unwrap();
        assert_eq!(fs.used_bytes(), 0);
    }

    /// An append past the capacity fails with `StorageFull` and appends
    /// nothing; an append that fills it exactly succeeds; the writer's own
    /// buffered bytes count.
    #[test]
    fn append_past_capacity_fails_and_writes_nothing() {
        let (fs, mut f) = durable_file(b"abc");
        fs.set_capacity(Some(10));
        assert_eq!(fs.capacity(), Some(10));
        f.append(b"defg").unwrap(); // 3 held + 4 buffered = 7
        let ops = fs.mutating_ops();
        let e = f.append(b"hijk").unwrap_err(); // 7 + 4 = 11 > 10
        assert!(full(&e), "{e:?}");
        assert_eq!(fs.mutating_ops(), ops + 1, "a rejected append is counted");
        assert_eq!(fs.full_rejections(), 1);
        assert_eq!(f.len(), 7, "nothing appended");
        f.append(b"hij").unwrap(); // exactly 10
        f.sync().unwrap();
        assert_eq!(fs.read_all(Path::new("/db/x")).unwrap(), b"abcdefghij");
        assert_eq!(fs.used_bytes(), 10);
        let e = f.append(b"k").unwrap_err();
        assert!(full(&e));
        assert_eq!(fs.read_all(Path::new("/db/x")).unwrap(), b"abcdefghij");
        // Lifting the capacity lets it through.
        fs.set_capacity(None);
        f.append(b"k").unwrap();
        f.sync().unwrap();
        assert_eq!(fs.used_bytes(), 11);
        assert_eq!(fs.full_rejections(), 2);
    }

    /// With short writes on, a rejected append hands over exactly what fits
    /// (the process buffer first) and empties the buffer.
    #[test]
    fn short_write_fills_the_disk_exactly() {
        let (fs, mut f) = durable_file(b"abc");
        fs.set_capacity(Some(8));
        fs.set_short_writes(Some(1));
        f.append(b"de").unwrap();
        let e = f.append(b"fghij").unwrap_err();
        assert!(full(&e));
        assert_eq!(fs.read_all(Path::new("/db/x")).unwrap(), b"abcdefgh");
        assert_eq!(fs.used_bytes(), 8);
        assert_eq!(f.len(), 8, "the buffer was emptied");
        // What was handed over is pending, not durable.
        for i in power_losses(&fs, 32, 9) {
            let b = i.read_all(Path::new("/db/x")).unwrap();
            assert!(b.starts_with(b"abc") && b.len() <= 8, "{b:?}");
        }
    }

    /// A hand-over past the capacity (another writer filled the disk after
    /// this one buffered) fails, drops the buffer, and, in a sync, loses no
    /// pending write.
    #[test]
    fn hand_over_past_capacity_fails_flush_and_sync() {
        let (fs, mut f) = durable_file(b"abc");
        f.append(b"de").unwrap();
        f.flush().unwrap(); // "de" pending
        f.append(b"fgh").unwrap(); // buffered
        let mut g = fs.create(Path::new("/db/y")).unwrap();
        fs.sync_dir(Path::new("/db")).unwrap();
        fs.set_capacity(Some(8));
        g.append(b"123").unwrap();
        g.flush().unwrap(); // 5 + 3 = 8: full
        assert_eq!(fs.used_bytes(), 8);
        let ops = fs.mutating_ops();
        let e = f.sync().unwrap_err();
        assert!(full(&e), "{e:?}");
        assert_eq!(fs.mutating_ops(), ops + 1);
        assert_eq!(fs.read_all(Path::new("/db/x")).unwrap(), b"abcde");
        assert_eq!(f.len(), 5, "the buffer was dropped");
        // The pending "de" was not lost by the failed sync: a later sync
        // makes it durable.
        f.sync().unwrap();
        for i in power_losses(&fs.fork(), 16, 10) {
            assert_eq!(i.read_all(Path::new("/db/x")).unwrap(), b"abcde");
        }
        // A flush fails the same way.
        g.append(b"4").unwrap_err();
        fs.set_capacity(Some(9));
        g.append(b"4").unwrap();
        let mut h = fs.create(Path::new("/db/z")).unwrap();
        h.append(b"!").unwrap();
        h.flush().unwrap(); // 9: full
        let e = g.flush().unwrap_err();
        assert!(full(&e));
        assert_eq!(fs.read_all(Path::new("/db/y")).unwrap(), b"123");
    }

    /// `create` and `rename` fail only when the bytes held after them would
    /// be past the capacity (it was set below what is held); `remove`
    /// always works and frees.
    #[test]
    fn create_and_rename_fail_only_over_capacity() {
        let (fs, _f) = durable_file(b"abcdef");
        fs.set_capacity(Some(6));
        // Exactly full: a create holds no bytes, so it fits.
        let _g = fs.create(Path::new("/db/y")).unwrap();
        fs.set_capacity(Some(5));
        let e = fs.create(Path::new("/db/z")).err().unwrap();
        assert!(full(&e));
        assert!(
            !fs.exists(Path::new("/db/z")),
            "a failed create changes nothing"
        );
        let e = fs
            .rename(Path::new("/db/x"), Path::new("/db/w"))
            .unwrap_err();
        assert!(full(&e));
        assert!(fs.exists(Path::new("/db/x")) && !fs.exists(Path::new("/db/w")));
        // A rename over the 6-byte file frees it: 0 bytes held after.
        fs.rename(Path::new("/db/y"), Path::new("/db/x")).unwrap();
        assert_eq!(fs.used_bytes(), 0);
        let (fs, _f) = durable_file(b"abcdef");
        fs.set_capacity(Some(0));
        fs.remove(Path::new("/db/x")).unwrap();
        assert_eq!(fs.used_bytes(), 0);
        fs.create(Path::new("/db/x")).unwrap();
    }

    /// The capacity survives both kinds of crash and a fork; a power loss
    /// that drops pending bytes frees them; the rejection count does not
    /// carry over.
    #[test]
    fn capacity_survives_crash_and_fork() {
        let (fs, mut f) = durable_file(b"abc");
        f.append(b"defgh").unwrap();
        f.flush().unwrap();
        fs.set_capacity(Some(8));
        f.append(b"!").unwrap_err();
        let fork = fs.fork();
        assert_eq!(fork.capacity(), Some(8));
        assert_eq!(fork.full_rejections(), 0);
        let p = fs.crash(CrashKind::Process, &mut SimRng::new(3));
        assert_eq!(p.capacity(), Some(8));
        assert_eq!(p.used_bytes(), 8);
        let mut g = p.create(Path::new("/db/y")).unwrap();
        assert!(full(&g.append(b"!").unwrap_err()));
        let mut freed = false;
        for i in power_losses(&p, 32, 11) {
            assert_eq!(i.capacity(), Some(8));
            let n = i.read_all(Path::new("/db/x")).unwrap().len() as u64;
            assert_eq!(i.used_bytes(), n);
            freed |= n < 8;
        }
        assert!(freed, "a power loss that drops pending bytes frees them");
    }

    /// With the capacity off nothing changes: no rejection, no extra
    /// operation, the same bytes.
    #[test]
    fn capacity_off_changes_nothing() {
        let run = |cap: Option<u64>| {
            let (fs, mut f) = durable_file(b"abc");
            fs.set_capacity(cap);
            for i in 0..50u8 {
                f.append(&[i; 37]).unwrap();
                if i % 3 == 0 {
                    f.flush().unwrap();
                }
            }
            f.sync().unwrap();
            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(4));
            (
                fs.mutating_ops(),
                fs.full_rejections(),
                img.read_all(Path::new("/db/x")).unwrap(),
            )
        };
        let off = run(None);
        assert_eq!(off.1, 0);
        assert_eq!(run(Some(u64::MAX)), off);
        assert_eq!(run(Some(3 + 50 * 37)), off, "exactly full is not over");
    }
}
