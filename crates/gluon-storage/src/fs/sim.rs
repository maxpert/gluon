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
//!   hand-over inside a `sync`) draws a fate: it survives whole, is lost, or
//!   is torn (each 512-byte sector it touches kept or dropped). The device
//!   writes a sector from the page cache whole, so each sector keeps a
//!   prefix of its write history (slice 031, review M1): once one write's
//!   part of a sector is dropped, every later write's part of that sector
//!   is dropped too. A later write can survive in sectors of its own while
//!   an earlier one is lost; the gap reads as zeros. Synced bytes always
//!   survive.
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
//! - **Hard links** ([`Fs::hard_link`], slice OPS-4) are a second name of the
//!   same file: its bytes, and what is durable of them, are shared, also in
//!   every crash image, and count once in [`SimFs::used_bytes`]. The new
//!   entry is pending in its own directory, like a create's, and survives a
//!   power loss whatever became of the first name.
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
//!   (or zero) contents instead. [`SimFs::set_evict`] (slice 031) models it
//!   on demand.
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
//!   - `Create`, `CreateDir`, `Rename`, `Remove`, `Link`: nothing changes.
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
//! [`SimFs::full_rejections`] counts the operations the capacity failed,
//! and [`SimFs::full_rejections_on`] (slice 031) those of one kind on one
//! path.
//!
//! # More device behaviours (slice 031)
//!
//! Four more model knobs, each off by default and, while off, changing no
//! draw, count or byte; each carries over to crash images and forks:
//!
//! - **Reordered directory operations** ([`SimFs::set_reorder_dir_ops`],
//!   G3). At a power loss each pending directory operation survives
//!   independently (a coin flip), not as a per-directory prefix. The kept
//!   ones are applied in the order they were issued, subject to name
//!   dependencies: a rename or a remove acts only on the very file it acted
//!   on when it was issued, so a rename whose source's create (or earlier
//!   rename) was lost moves nothing, and a remove only affects an entry that
//!   exists. A successful `sync` of a file (a writer's, or
//!   [`Fs::sync_file`]) also marks that file's own pending create as one
//!   the file system may have persisted with it (btrfs log tree, ext4
//!   fast_commit): it then survives with probability 3/4 instead of 1/2.
//!   [`SimFs::pending_dir_ops`] and [`SimFs::crash_keeping_dir_ops`] let a
//!   test choose the surviving subset itself, with or without the knob.
//! - **Stale blocks** ([`SimFs::set_stale_reads`], G4). On a power loss, a
//!   region inside a file's new size whose data did not survive (a gap
//!   before a later write that did, a zero extension, a write a failed sync
//!   lost) reads as stale bytes instead of zeros (ext4 `data=writeback`):
//!   the bytes at the same offsets of a recently deleted file, when one is
//!   long enough, or random bytes. Each dropped region draws its source.
//!   To bound memory, only the first [`STALE_MAX`] bytes of a dropped region
//!   are filled; the rest stays zero. Only blocks allocated after the last
//!   sync can hold stale bytes (review L1): filling starts at the durable
//!   length rounded up to 4 KiB, so `[durable_len, block end)` reads as
//!   written or zeros, and so does a lost write below that point.
//! - **Eviction after a failed sync** ([`SimFs::set_evict`], G7). A
//!   [`CrashKind::Process`] image drops the pages a failed sync lost, each
//!   lost write drawing one of: still cached (readable, as without the
//!   knob), evicted to zeros, or evicted to its old contents. A write
//!   appends, so its old contents are zeros too, except for a lost write at
//!   the very end of the file: its old contents are no bytes at all (the
//!   file reads back as long as it was before it, as after the inode itself
//!   was evicted). [`SimFs::evict_lost`] does the same to a running file
//!   system (a same-boot reopen).
//! - **Torn sectors and atomic pages** ([`SimFs::set_torn_sectors`],
//!   [`SimFs::set_page_tears`], G14). A torn pending write normally keeps or
//!   drops each 512-byte sector it touches whole. With torn sectors, each
//!   sector is kept, dropped, or cut: a non-empty strict prefix of the
//!   write's bytes in it persists (a device without power-loss protection),
//!   and the sector's later writes are dropped, so the sector keeps a byte
//!   prefix of its content as of the last write kept. With page tears,
//!   4 KiB pages are the unit instead, with the same prefix rule. With
//!   both, each file draws which of the two its power loss uses.
//!
//! Every file of a crash image (not of a fork) remembers what it held
//! before the first crash of the chain that made it, and its synced length
//! then (`SimFs::synced_len`: the durable length less anything a failed
//! sync lost). `SimFs::crash_tail_only` tells whether every byte the
//! crashes changed lies at or past that length, which the harness's WAL
//! v1 tail rule needs (slice 031, ruling 1). `SimFs::rot` marks a file, so
//! it never is. This draws nothing and changes no byte.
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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use super::{FileLock, Fs, ReadableFile, WritableFile};

const SECTOR: u64 = 512;
/// Slice 031 (G14): the atomic unit of [`SimFs::set_page_tears`].
const PAGE: u64 = 4096;
/// Slice 031 (G4): the most bytes of one dropped region that
/// [`SimFs::set_stale_reads`] fills with stale bytes.
pub const STALE_MAX: u64 = 1 << 20;
/// Slice 031 (G4): how many deleted files a file system remembers as
/// sources of stale bytes.
const GRAVEYARD: usize = 4;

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
    /// [`Fs::hard_link`]; the predicate sees both paths, and either matches.
    Link,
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
    /// Slice 031 (G3): pending directory operations survive independently.
    reorder: bool,
    /// Slice 031 (G4): dropped regions read as stale bytes.
    stale: bool,
    /// Slice 031 (G7): a Process image evicts what a failed sync lost.
    evict: bool,
    /// Slice 031 (G14): a torn sector may keep a prefix of itself.
    torn_sectors: bool,
    /// Slice 031 (G14): 4 KiB pages are the unit a tear keeps or drops.
    page_tears: bool,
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
    /// Slice 031 (ruling 1): in a crash image, what the file held before
    /// the first crash of the chain that made this image, and its synced
    /// length then (see [`SimFs::crash_tail_only`]). `None` outside crash
    /// images, and in forks.
    origin: Option<Arc<Origin>>,
    /// Slice 031: [`SimFs::rot`] flipped a bit of this file.
    rotted: bool,
}

/// Slice 031 (review L5): images each new model knob changed, in this
/// process (one test binary): `reorder`, `stale`, `evict`, `torn-sector`.
/// Diagnostics only: nothing reads them to decide anything.
static FIRINGS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// What the new model knobs changed in one image (see [`FIRINGS`]).
#[derive(Debug, Default, Clone, Copy)]
struct Fired {
    reorder: bool,
    stale: bool,
    evict: bool,
    torn: bool,
}

impl Fired {
    fn count(self) {
        for (i, on) in [self.reorder, self.stale, self.evict, self.torn]
            .into_iter()
            .enumerate()
        {
            if on {
                FIRINGS[i].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Slice 031 (ruling 1): a file's bytes as written before a crash, and the
/// length of them a sync had made durable.
#[derive(Debug)]
struct Origin {
    written: Data,
    synced: u64,
}

impl Node {
    /// The length of this file a successful sync made durable: its durable
    /// length, less anything a failed sync lost below it.
    fn synced_len(&self) -> u64 {
        let lost = self.lost.iter().map(|&(o, _)| o).min();
        lost.map_or(self.durable_len as u64, |o| o.min(self.durable_len as u64))
    }

    /// The origin of a crash image of this file: its own, if it is itself
    /// in a crash image (the chain's first crash is what was written), or
    /// what it holds now.
    fn origin_for_crash(&self) -> Arc<Origin> {
        match &self.origin {
            Some(o) if o.synced <= self.synced_len() => Arc::clone(o),
            Some(o) => Arc::new(Origin {
                written: o.written.clone(),
                synced: self.synced_len().min(o.synced),
            }),
            None => Arc::new(Origin {
                written: self.data.clone(),
                synced: self.synced_len(),
            }),
        }
    }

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
    /// The file created. Slice 031 (G3): whether a successful sync of the
    /// file may have persisted this create with it.
    Create(PathBuf, NodeRef, bool),
    /// Slice 031 (G3): with the file it moved.
    Rename(PathBuf, PathBuf, NodeRef),
    /// Slice 031 (G3): with the file it removed.
    Remove(PathBuf, NodeRef),
    Mkdir(PathBuf),
    Rmdir(PathBuf),
    /// Slice OPS-4: from, to, and the file both name.
    Link(PathBuf, PathBuf, NodeRef),
}

impl DirOp {
    /// A copy whose nodes `copy` maps.
    fn map(&self, mut copy: impl FnMut(&NodeRef) -> NodeRef) -> DirOp {
        match self {
            DirOp::Create(p, n, s) => DirOp::Create(p.clone(), copy(n), *s),
            DirOp::Rename(a, b, n) => DirOp::Rename(a.clone(), b.clone(), copy(n)),
            DirOp::Remove(p, n) => DirOp::Remove(p.clone(), copy(n)),
            DirOp::Mkdir(p) => DirOp::Mkdir(p.clone()),
            DirOp::Rmdir(p) => DirOp::Rmdir(p.clone()),
            DirOp::Link(a, b, n) => DirOp::Link(a.clone(), b.clone(), copy(n)),
        }
    }

    /// What [`SimFs::pending_dir_ops`] shows.
    fn describe(&self) -> String {
        match self {
            DirOp::Create(p, _, _) => format!("create {}", p.display()),
            DirOp::Rename(a, b, _) => format!("rename {} -> {}", a.display(), b.display()),
            DirOp::Remove(p, _) => format!("remove {}", p.display()),
            DirOp::Mkdir(p) => format!("mkdir {}", p.display()),
            DirOp::Rmdir(p) => format!("rmdir {}", p.display()),
            DirOp::Link(a, b, _) => format!("link {} -> {}", a.display(), b.display()),
        }
    }
}

/// A pending directory operation and (slice 031) its place in the order
/// all of them were issued in.
#[derive(Debug)]
struct Logged {
    seq: u64,
    op: DirOp,
}

/// Slice 031 (G3): which pending directory operations a power loss keeps.
#[derive(Clone, Copy)]
enum DirKeep<'a> {
    /// A random prefix of each directory's (the model without the knob).
    Prefix,
    /// Each one independently (`set_reorder_dir_ops`).
    Independent,
    /// Those the predicate accepts, by index in issue order
    /// ([`SimFs::crash_keeping_dir_ops`]).
    Given(&'a dyn Fn(usize) -> bool),
}

#[derive(Debug)]
struct State {
    names: BTreeMap<PathBuf, NodeRef>,
    durable_names: BTreeMap<PathBuf, NodeRef>,
    dirs: BTreeSet<PathBuf>,
    durable_dirs: BTreeSet<PathBuf>,
    dir_log: BTreeMap<PathBuf, Vec<Logged>>,
    /// Slice 031: directory operations logged so far (orders them).
    dir_seq: u64,
    /// Slice 031 (G4): the bytes of recently deleted files, newest last,
    /// kept only with stale reads on; carried over to crash images.
    graveyard: Vec<Data>,
    /// Slice 031: what the capacity failed, by operation and path.
    full_log: Vec<(SimOp, PathBuf)>,
    /// Slice 031 (review L2): the files whose lost pages eviction dropped:
    /// by the process crash that made this image, or by
    /// [`SimFs::evict_lost`] on this file system.
    evicted: BTreeSet<PathBuf>,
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
    /// Slice 046: the simulated device and the virtual clock it drives
    /// ([`SimFs::set_device`]); a crash image starts with none.
    device: Option<SimDev>,
}

/// Slice 046 (§5): a [`SimDevice`](super::SimDevice) in use: its jitter's
/// generator and the virtual clock each read advances.
#[derive(Debug)]
struct SimDev {
    dev: super::SimDevice,
    rng: SimRng,
    clock: Arc<SimClock>,
}

impl SimDev {
    /// The service time of a read of `len` bytes: `a + b·p`, `p =
    /// ceil(len / 4096)`, scaled by a jitter factor drawn uniformly from
    /// `[1 − j/100, 1 + j/100]` (in whole percent).
    fn service_ns(&mut self, len: usize) -> u64 {
        let d = self.dev;
        let pages = (len as u64).div_ceil(4096);
        let mut svc = d
            .base_ns
            .saturating_add(d.ns_per_page.saturating_mul(pages));
        if d.jitter_pct > 0 {
            let j = u64::from(d.jitter_pct.min(99));
            let f = 100 - j + self.rng.below(2 * j + 1);
            svc = svc.saturating_mul(f) / 100;
        }
        svc
    }
}

/// Slice 046: a [`SimFs`]'s virtual clock: single-threaded, each read
/// advances it by exactly its service time on the device; with threads, by
/// every read's, in whatever order they run. Monotonic either way.
#[derive(Debug, Default)]
struct SimClock {
    ns: std::sync::atomic::AtomicU64,
}

impl super::IoClock for SimClock {
    fn now_ns(&self) -> u64 {
        self.ns.load(std::sync::atomic::Ordering::Acquire)
    }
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
            state: Arc::new(Mutex::new(image_state(
                Image {
                    names: BTreeMap::new(),
                    durable_names: BTreeMap::new(),
                    dirs: BTreeSet::new(),
                    durable_dirs: BTreeSet::new(),
                    dir_log: BTreeMap::new(),
                    dir_seq: 0,
                    graveyard: Vec::new(),
                },
                Knobs::default(),
            ))),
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
            CrashKind::PowerLoss => {
                let keep = if st.knobs.reorder {
                    DirKeep::Independent
                } else {
                    DirKeep::Prefix
                };
                power_loss_image(&st, rng, keep)
            }
        };
        SimFs {
            state: Arc::new(Mutex::new(image)),
        }
    }

    /// Slice 031 (G3): the directory operations pending now, in the order
    /// they were issued, as `"create /db/x"`, `"rename /db/a -> /db/b"`,
    /// `"remove /db/x"`, `"mkdir /db/d"`, `"rmdir /db/d"` or
    /// `"link /db/a -> /db/b"`. The indices of
    /// [`SimFs::crash_keeping_dir_ops`] refer to this list.
    pub fn pending_dir_ops(&self) -> Vec<String> {
        let st = lock(&self.state);
        let mut ops: Vec<&Logged> = st.dir_log.values().flatten().collect();
        ops.sort_by_key(|l| l.seq);
        ops.iter().map(|l| l.op.describe()).collect()
    }

    /// Slice 031 (G3): the image of a power loss that keeps exactly the
    /// pending directory operations whose index in
    /// [`SimFs::pending_dir_ops`] `keep` accepts, applied in issue order
    /// under the name dependencies of [`SimFs::set_reorder_dir_ops`]
    /// (a rename or remove acts only on the file it acted on). File data
    /// meets its usual random fate, drawn from `rng`. `self` is left
    /// powered off.
    pub fn crash_keeping_dir_ops(&self, keep: impl Fn(usize) -> bool, rng: &mut SimRng) -> SimFs {
        let mut st = lock(&self.state);
        st.powered_off = true;
        let image = power_loss_image(&st, rng, DirKeep::Given(&keep));
        SimFs {
            state: Arc::new(Mutex::new(image)),
        }
    }

    /// Slice 031 (G3): whether a power loss keeps each pending directory
    /// operation independently, under name dependencies, and whether a
    /// file's sync may persist its own create (module docs).
    pub fn set_reorder_dir_ops(&self, on: bool) {
        lock(&self.state).knobs.reorder = on;
    }

    /// Slice 031 (G4): whether a power loss fills the dropped regions inside
    /// a file's new size with stale bytes (a deleted file's, or random)
    /// instead of zeros.
    pub fn set_stale_reads(&self, on: bool) {
        lock(&self.state).knobs.stale = on;
    }

    /// Slice 031 (G7): whether a [`CrashKind::Process`] image evicts the
    /// pages a failed sync lost (module docs).
    pub fn set_evict(&self, on: bool) {
        lock(&self.state).knobs.evict = on;
    }

    /// Slice 031 (G7): evicts the pages a failed sync lost from this running
    /// file system now, as a [`CrashKind::Process`] image with
    /// [`SimFs::set_evict`] does, whether or not that knob is on: each lost
    /// write stays cached, reads as zeros, or (at the end of its file)
    /// is cut off, drawn from `rng`. For a same-boot reopen, once the store
    /// that wrote the files is closed. Returns how many lost writes it
    /// evicted. Not an operation: nothing is counted.
    pub fn evict_lost(&self, rng: &mut SimRng) -> u64 {
        let mut st = lock(&self.state);
        let mut seen: BTreeSet<*const Mutex<Node>> = BTreeSet::new();
        let mut evicted = 0;
        let mut paths = Vec::new();
        for (p, n) in &st.names {
            if seen.insert(Arc::as_ptr(n)) {
                let k = evict_node(&mut lock(n), rng);
                if k > 0 {
                    paths.push(p.clone());
                }
                evicted += k;
            }
        }
        st.evicted.extend(paths);
        if evicted > 0 {
            Fired {
                evict: true,
                ..Fired::default()
            }
            .count();
        }
        evicted
    }

    /// Slice 031 (review L2): the files whose lost pages eviction dropped,
    /// by the process crash that made this image or by
    /// [`SimFs::evict_lost`] here. Ascending.
    pub fn evicted_paths(&self) -> Vec<PathBuf> {
        lock(&self.state).evicted.iter().cloned().collect()
    }

    /// Slice 031 (review L5): how many images each new model knob changed
    /// in this process (one test binary), in order `reorder`, `stale`,
    /// `evict`, `torn-sector`. An image counts for a knob if the knob made
    /// a difference to it: a directory operation kept out of its
    /// directory's order; a stale byte filled in; a lost write evicted (or
    /// [`SimFs::evict_lost`] evicting one); a sector cut inside itself, or
    /// a torn write kept or dropped by 4 KiB pages.
    pub fn knob_firings() -> [(&'static str, u64); 4] {
        let n = |i: usize| FIRINGS[i].load(Ordering::Relaxed);
        [
            ("reorder", n(0)),
            ("stale", n(1)),
            ("evict", n(2)),
            ("torn-sector", n(3)),
        ]
    }

    /// Slice 031 (G14): whether a torn sector may keep a non-empty strict
    /// prefix of a write's bytes in it.
    pub fn set_torn_sectors(&self, on: bool) {
        lock(&self.state).knobs.torn_sectors = on;
    }

    /// Slice 031 (G14): whether a tear keeps or drops whole 4 KiB pages
    /// instead of 512-byte sectors (with torn sectors on too, each torn
    /// write draws which).
    pub fn set_page_tears(&self, on: bool) {
        lock(&self.state).knobs.page_tears = on;
    }

    /// Slice 031: how many operations of kind `op` on `path` the capacity
    /// has failed on this file system. A hand-over is counted as the
    /// `Flush` or `Sync` it was part of; a rename by its target.
    pub fn full_rejections_on(&self, op: SimOp, path: &Path) -> u64 {
        lock(&self.state)
            .full_log
            .iter()
            .filter(|(o, p)| *o == op && p == path)
            .count() as u64
    }

    /// Slice 031 (ruling 1): the length of the file at `path` a successful
    /// sync has made durable (its durable length, less anything a failed
    /// sync lost below it); `None` if there is no such file.
    pub fn synced_len(&self, path: &Path) -> Option<u64> {
        let st = lock(&self.state);
        st.names.get(path).map(|n| lock(n).synced_len())
    }

    /// Slice 031 (ruling 1): whether the file at `path` is in a crash image
    /// (through any chain of crashes) and every byte the crashes changed,
    /// compared with what was written before the chain's first crash, lies
    /// at or past the synced length it had then. Bytes written since are
    /// past it too, so they count as such. False for a file no crash made,
    /// a fork's, a file [`SimFs::rot`] flipped a bit of, or a missing one.
    pub fn crash_tail_only(&self, path: &Path) -> bool {
        let st = lock(&self.state);
        let Some(n) = st.names.get(path) else {
            return false;
        };
        let n = lock(n);
        let Some(o) = n.origin.as_ref() else {
            return false;
        };
        if n.rotted {
            return false;
        }
        let synced = o.synced as usize;
        if n.data.len() < synced || o.written.len() < synced {
            return false;
        }
        const CHUNK: usize = 64 << 10;
        let (mut a, mut b) = (vec![0u8; CHUNK], vec![0u8; CHUNK]);
        let mut at = 0;
        while at < synced {
            let len = CHUNK.min(synced - at);
            n.data.read(at, &mut a[..len]);
            o.written.read(at, &mut b[..len]);
            if a[..len] != b[..len] {
                return false;
            }
            at += len;
        }
        true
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

    /// Slice 046 (§5): with `Some(dev)`, [`Fs::io_clock`] returns this file
    /// system's virtual clock, which each op advances by its service time
    /// on `dev` (exact single-threaded); `None` removes the device and the
    /// clock.
    ///
    /// The clock advances on each `read_exact_at` (and so `read_block`) by
    /// `a + b·p` with jitter; channels and the IOPS cap are not modelled
    /// here (decision: single-threaded they never bind at depth 1, and the
    /// controller's own tests use the discrete-event model). A device set
    /// again keeps the clock, so it never goes back.
    pub fn set_device(&self, dev: Option<super::SimDevice>) {
        let mut st = lock(&self.state);
        let clock = st
            .device
            .as_ref()
            .map_or_else(|| Arc::new(SimClock::default()), |d| Arc::clone(&d.clock));
        st.device = dev.map(|dev| SimDev {
            dev,
            rng: SimRng::new(dev.seed ^ 0x5EED_DE1C_E000_0046),
            clock,
        });
    }

    /// Slice 046: advances the virtual clock by a read of `len` bytes.
    fn read_service(&self, len: usize) {
        let mut st = lock(&self.state);
        if let Some(d) = st.device.as_mut() {
            let svc = d.service_ns(len);
            d.clock
                .ns
                .fetch_add(svc, std::sync::atomic::Ordering::AcqRel);
        }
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
    fn no_space(st: &mut State, op: SimOp, what: &str, p: &Path) -> io::Error {
        st.full_rejections += 1;
        st.full_log.push((op, p.to_path_buf()));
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
    fn check_held(st: &mut State, freed: u64, op: SimOp, what: &str, p: &Path) -> io::Result<()> {
        match st.knobs.capacity {
            Some(c) if used(st).saturating_sub(freed) > c => Err(SimFs::no_space(st, op, what, p)),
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
        n.rotted = true;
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
        let seq = st.dir_seq;
        st.dir_seq += 1;
        st.dir_log.entry(dir).or_default().push(Logged { seq, op });
    }

    /// Slice 031 (G3): after a successful sync of `node`, with reordering
    /// on, its pending create may have been persisted with it.
    fn note_file_sync(st: &mut State, node: &NodeRef) {
        if !st.knobs.reorder {
            return;
        }
        for l in st.dir_log.values_mut().flatten() {
            if let DirOp::Create(_, n, synced) = &mut l.op
                && Arc::ptr_eq(n, node)
            {
                *synced = true;
            }
        }
    }

    /// Slice 031 (G4): with stale reads on, remembers the bytes of a file
    /// that loses its last name, as a source of stale blocks.
    fn bury(st: &mut State, node: &NodeRef) {
        if !st.knobs.stale || st.names.values().any(|n| Arc::ptr_eq(n, node)) {
            return;
        }
        let data = lock(node).data.clone();
        if data.is_empty() {
            return;
        }
        if st.graveyard.len() == GRAVEYARD {
            st.graveyard.remove(0);
        }
        st.graveyard.push(data);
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

/// Applies `op` as a directory sync, or a power loss that keeps a prefix of
/// the directory's operations, does: a rename or remove acts on whatever
/// file has the name.
fn apply_dir_op(names: &mut BTreeMap<PathBuf, NodeRef>, dirs: &mut BTreeSet<PathBuf>, op: &DirOp) {
    match op {
        DirOp::Create(p, n, _) | DirOp::Link(_, p, n) => {
            names.insert(p.clone(), n.clone());
        }
        DirOp::Rename(from, to, _) => {
            if let Some(n) = names.remove(from) {
                names.insert(to.clone(), n);
            }
        }
        DirOp::Remove(p, _) => {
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

/// Slice 031 (G3): applies `op` out of order, under name dependencies: a
/// rename or remove acts only if its name still holds the file it acted on
/// when it was issued.
fn apply_dir_op_checked(
    names: &mut BTreeMap<PathBuf, NodeRef>,
    dirs: &mut BTreeSet<PathBuf>,
    op: &DirOp,
) {
    let holds = |names: &BTreeMap<PathBuf, NodeRef>, p: &PathBuf, n: &NodeRef| {
        names.get(p).is_some_and(|m| Arc::ptr_eq(m, n))
    };
    match op {
        DirOp::Rename(from, _, n) | DirOp::Remove(from, n) if !holds(names, from, n) => {}
        _ => apply_dir_op(names, dirs, op),
    }
}

/// Whether `p` has no parent directory to hold its entry (a root).
fn is_root(p: &Path) -> bool {
    p.parent().is_none_or(|q| q.as_os_str().is_empty())
}

/// The disk state an image starts from.
struct Image {
    names: BTreeMap<PathBuf, NodeRef>,
    durable_names: BTreeMap<PathBuf, NodeRef>,
    dirs: BTreeSet<PathBuf>,
    durable_dirs: BTreeSet<PathBuf>,
    dir_log: BTreeMap<PathBuf, Vec<Logged>>,
    dir_seq: u64,
    graveyard: Vec<Data>,
}

/// A fresh, powered state.
fn image_state(img: Image, knobs: Knobs) -> State {
    State {
        names: img.names,
        durable_names: img.durable_names,
        dirs: img.dirs,
        durable_dirs: img.durable_dirs,
        dir_log: img.dir_log,
        dir_seq: img.dir_seq,
        graveyard: img.graveyard,
        full_log: Vec::new(),
        evicted: BTreeSet::new(),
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
        device: None,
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

/// Slice 031 (G7): evicts the writes a failed sync lost from `n` (module
/// docs): each stays cached, reads as zeros, or reads as its old contents,
/// which for a write at the end of the file means it is cut off. Returns
/// how many it evicted.
fn evict_node(n: &mut Node, rng: &mut SimRng) -> u64 {
    let mut lost = n.lost.clone();
    lost.sort_unstable();
    let mut evicted = 0;
    // From the end, so that a cut-off tail can expose the write before it.
    for &(off, len) in lost.iter().rev() {
        let end = off + len;
        if off >= n.data.len() as u64 {
            continue; // Cut off already, with a later write.
        }
        match rng.below(3) {
            0 => continue,
            1 => n.data.zero(off as usize, end as usize),
            _ => {
                let at_end = end >= n.data.len() as u64 && off >= n.durable_len as u64;
                if at_end {
                    n.data.truncate(off as usize);
                    n.pending.retain(|&(o, _)| o < off);
                } else {
                    n.data.zero(off as usize, end as usize);
                }
            }
        }
        evicted += 1;
    }
    let len = n.data.len() as u64;
    n.lost.retain(|&(o, _)| o < len);
    evicted
}

/// After a process crash: everything stays visible, and everything pending
/// (appends, lost ranges, directory operations) stays pending. Nodes are
/// copied so that the image is independent of the crashed file system.
///
/// With partial process writes on (slice 030) and an `rng`, the write a
/// power cut struck keeps only a random prefix. With eviction on (slice
/// 031) and an `rng`, the writes a failed sync lost may be evicted.
fn process_image(st: &State, mut rng: Option<&mut SimRng>) -> State {
    let mut in_flight = None;
    if st.knobs.partial_process_writes
        && let (Some((node, off, len)), Some(rng)) = (&st.in_flight, rng.as_deref_mut())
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
    if rng.is_some() {
        // Slice 031 (ruling 1): a crash image records what was written.
        for (p, n) in &names {
            if let Some(before) = st.names.get(p) {
                let o = lock(before).origin_for_crash();
                let mut n = lock(n);
                if n.origin.is_none() {
                    n.origin = Some(o);
                }
            }
        }
    }
    let dir_log = st
        .dir_log
        .iter()
        .map(|(d, ops)| {
            let ops = ops
                .iter()
                .map(|l| Logged {
                    seq: l.seq,
                    op: l.op.map(&mut copy),
                })
                .collect();
            (d.clone(), ops)
        })
        .collect();
    let mut evicted = BTreeSet::new();
    if st.knobs.evict
        && let Some(rng) = rng
    {
        let mut seen: BTreeSet<*const Mutex<Node>> = BTreeSet::new();
        for (p, n) in &names {
            if seen.insert(Arc::as_ptr(n)) && evict_node(&mut lock(n), rng) > 0 {
                evicted.insert(p.clone());
            }
        }
        if !evicted.is_empty() {
            Fired {
                evict: true,
                ..Fired::default()
            }
            .count();
        }
    }
    let mut img = image_state(
        Image {
            names,
            durable_names,
            dirs: st.dirs.clone(),
            durable_dirs: st.durable_dirs.clone(),
            dir_log,
            dir_seq: st.dir_seq,
            graveyard: st.graveyard.clone(),
        },
        st.knobs,
    );
    img.evicted = evicted;
    img
}

/// After a power loss: durable state, plus the pending directory operations
/// `keep` keeps (by default a random prefix of each directory's), plus a
/// random fate for each pending append.
fn power_loss_image(st: &State, rng: &mut SimRng, keep: DirKeep<'_>) -> State {
    let mut fired = Fired::default();
    let mut names = st.durable_names.clone();
    let mut dirs = st.durable_dirs.clone();
    match keep {
        DirKeep::Prefix => {
            for ops in st.dir_log.values() {
                let keep = rng.below(ops.len() as u64 + 1) as usize;
                for l in &ops[..keep] {
                    apply_dir_op(&mut names, &mut dirs, &l.op);
                }
            }
        }
        DirKeep::Independent | DirKeep::Given(_) => {
            // Slice 031 (G3): drawn per directory, applied in issue order.
            let mut kept: Vec<&Logged> = Vec::new();
            let mut all: Vec<&Logged> = st.dir_log.values().flatten().collect();
            all.sort_by_key(|l| l.seq);
            match keep {
                DirKeep::Given(f) => {
                    kept.extend(
                        all.iter()
                            .enumerate()
                            .filter(|(i, _)| f(*i))
                            .map(|(_, l)| *l),
                    );
                }
                _ => {
                    for ops in st.dir_log.values() {
                        let mut dropped_one = false;
                        for l in ops {
                            let p = if matches!(l.op, DirOp::Create(_, _, true)) {
                                3
                            } else {
                                2
                            };
                            if rng.chance(p, 4) {
                                kept.push(l);
                                // Kept after an earlier one was dropped: out
                                // of the directory's order.
                                fired.reorder |= dropped_one;
                            } else {
                                dropped_one = true;
                            }
                        }
                    }
                    kept.sort_by_key(|l| l.seq);
                }
            }
            for l in kept {
                apply_dir_op_checked(&mut names, &mut dirs, &l.op);
            }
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
                let before = lock(&node);
                let data = power_loss_data(&before, rng, &st.knobs, &st.graveyard, &mut fired);
                let durable_len = data.len();
                Arc::new(Mutex::new(Node {
                    data,
                    durable_len,
                    origin: Some(before.origin_for_crash()),
                    rotted: before.rotted,
                    ..Node::default()
                }))
            })
            .clone();
        new_names.insert(path, image);
    }
    fired.count();
    image_state(
        Image {
            names: new_names.clone(),
            durable_names: new_names,
            dirs: kept_dirs.clone(),
            durable_dirs: kept_dirs,
            dir_log: BTreeMap::new(),
            dir_seq: 0,
            graveyard: st.graveyard.clone(),
        },
        st.knobs,
    )
}

/// The bytes of `n` after a power loss. With `zero_extend` (slice 030, G5)
/// the size may also reach the end of one pending or lost write, the bytes
/// that did not survive reading as zeros. Slice 031: torn sectors and page
/// tears (G14) change how a torn write persists, and stale reads (G4) fill
/// what did not survive with stale bytes.
///
/// Slice 031 (review M1): the device writes a unit (a 512-byte sector, or
/// with page tears a 4 KiB page) from the page cache whole, so what
/// survives of each unit is a prefix of its write history: once one
/// write's part of the unit is dropped, every later write's part of it is
/// dropped too. Each pending write draws a fate (lost, whole, or torn:
/// per unit kept or dropped, or with torn sectors cut to a prefix); a unit
/// then keeps its writes' parts up to the first that is not kept whole,
/// that one's prefix included. A cut sector so keeps a byte prefix of its
/// content as of the last write kept.
fn power_loss_data(
    n: &Node,
    rng: &mut SimRng,
    knobs: &Knobs,
    graveyard: &[Data],
    fired: &mut Fired,
) -> Data {
    #[derive(Clone, Copy)]
    enum Part {
        Drop,
        Whole,
        Prefix(u64),
    }
    let mut out = n.data.prefix(n.durable_len);
    // Slice 031 (G4): the pending bytes that survived, with stale reads on.
    let mut kept: Vec<(u64, u64)> = Vec::new();
    // The unit, drawn per file: with both tear modes, sectors that may be
    // cut, or whole pages.
    let page =
        knobs.page_tears && !n.pending.is_empty() && (!knobs.torn_sectors || rng.chance(1, 2));
    let unit = if page { PAGE } else { SECTOR };
    let intra = knobs.torn_sectors && !page;
    // Each pending write's part of each unit it touches, in write order.
    let mut units: BTreeMap<u64, Vec<(u64, u64, Part)>> = BTreeMap::new();
    for &(off, len) in &n.pending {
        let fate = rng.below(3);
        fired.torn |= page && fate == 2;
        let mut s = off - off % unit;
        while s < off + len {
            let lo = s.max(off);
            let hi = (s + unit).min(off + len);
            let part = match fate {
                0 => Part::Drop,
                1 => Part::Whole,
                _ if intra => match rng.below(3) {
                    0 => Part::Drop,
                    1 => Part::Whole,
                    _ if hi - lo >= 2 => Part::Prefix(1 + rng.below(hi - lo - 1)),
                    _ => Part::Whole,
                },
                _ if rng.chance(1, 2) => Part::Whole,
                _ => Part::Drop,
            };
            units.entry(s / unit).or_default().push((lo, hi, part));
            s += unit;
        }
    }
    for parts in units.values() {
        let start = parts[0].0;
        let mut end = start;
        for &(lo, hi, part) in parts {
            match part {
                Part::Whole => end = hi,
                Part::Prefix(k) => {
                    end = lo + k;
                    fired.torn = true;
                    break;
                }
                Part::Drop => break,
            }
        }
        if end > start {
            write_at(&mut out, &n.data, start, end);
            if knobs.stale {
                kept.push((start, end));
            }
        }
    }
    if knobs.zero_extend {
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
    if knobs.stale {
        fired.stale |= fill_stale(&mut out, n, &kept, rng, graveyard);
    }
    out
}

/// Slice 031 (G4): fills each region of `out` that holds no surviving data,
/// what a failed sync lost and the unsynced bytes past `n`'s durable length
/// that `kept` does not cover, with stale bytes: those at the same offsets
/// of one file of `graveyard` that reaches them, or random bytes; each
/// region draws its source. At most [`STALE_MAX`] bytes of each.
///
/// Slice 031 (review L1): only blocks allocated after the last sync can
/// hold stale bytes, so filling starts at the durable length rounded up to
/// 4 KiB; bytes in `[durable_len, block end)` read as written or zeros.
/// Returns whether it filled any byte.
fn fill_stale(
    out: &mut Data,
    n: &Node,
    kept: &[(u64, u64)],
    rng: &mut SimRng,
    graveyard: &[Data],
) -> bool {
    let len = out.len() as u64;
    // Every byte that did not survive: lost writes, and the gaps of `kept`
    // past the durable length.
    let mut dropped: Vec<(u64, u64)> = n
        .lost
        .iter()
        .map(|&(o, l)| (o, (o + l).min(len)))
        .filter(|&(lo, hi)| lo < hi)
        .collect();
    let mut cover: Vec<(u64, u64)> = kept.to_vec();
    cover.extend(n.lost.iter().map(|&(o, l)| (o, o + l)));
    cover.sort_unstable();
    let mut at = (n.durable_len as u64).min(len);
    for &(lo, hi) in &cover {
        if lo > at && at < len {
            dropped.push((at, lo.min(len)));
        }
        at = at.max(hi);
    }
    if at < len {
        dropped.push((at, len));
    }
    dropped.sort_unstable();
    let floor = (n.durable_len as u64).div_ceil(PAGE) * PAGE;
    let mut filled = false;
    for (lo, hi) in dropped {
        let lo = lo.max(floor);
        if lo >= hi {
            continue;
        }
        filled = true;
        let hi = hi.min(lo + STALE_MAX);
        let fits: Vec<&Data> = graveyard.iter().filter(|d| d.len() as u64 >= hi).collect();
        let pick = rng.below(fits.len() as u64 + 1) as usize;
        let mut bytes = vec![0u8; (hi - lo) as usize];
        match fits.get(pick) {
            Some(d) => d.read(lo as usize, &mut bytes),
            None => {
                for c in bytes.chunks_mut(8) {
                    let r = rng.next_u64().to_le_bytes();
                    c.copy_from_slice(&r[..c.len()]);
                }
            }
        }
        let mut src = Data::default();
        src.resize_zeros(lo as usize);
        src.extend_from_slice(&bytes);
        out.copy_from(&src, lo as usize, hi as usize);
    }
    filled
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
    fn over_capacity(&self, st: &mut State, op: SimOp) -> Option<io::Error> {
        let room = SimFs::room(st)?;
        if self.buf.len() as u64 <= room {
            return None;
        }
        Some(SimFs::no_space(st, op, "write to", &self.path))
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
            let e = SimFs::no_space(&mut st, SimOp::Append, "append to", &path);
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
            if let Some(e) = self.over_capacity(&mut st, SimOp::Flush) {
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
            && let Some(e) = self.over_capacity(&mut st, SimOp::Sync)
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
        lock(&self.node).sync(st.fail_syncs)?;
        SimFs::note_file_sync(&mut st, &self.node);
        Ok(())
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
        drop(n);
        self.fs.read_service(buf.len());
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
        SimFs::check_held(&mut st, 0, SimOp::Create, "create", path)?;
        let node: NodeRef = Arc::default();
        st.names.insert(path.to_path_buf(), node.clone());
        SimFs::log_dir_op(
            &mut st,
            parent(path),
            DirOp::Create(path.to_path_buf(), node.clone(), false),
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
            SimFs::check_held(&mut st, freed, SimOp::Rename, "rename to", to)?;
        }
        let node = st.names.remove(from).ok_or_else(|| not_found(from))?;
        let replaced = st.names.insert(to.to_path_buf(), node.clone());
        // Logged against the target directory, as one atomic operation. The
        // engine renames within one directory, except open's moves into
        // `lost/` (slice 026), which sync the target, then the source.
        SimFs::log_dir_op(
            &mut st,
            parent(to),
            DirOp::Rename(from.to_path_buf(), to.to_path_buf(), node),
        );
        // Slice 031 (G4): a file the rename replaced is deleted.
        if let Some(r) = replaced {
            SimFs::bury(&mut st, &r);
        }
        Ok(())
    }

    fn hard_link(&self, from: &Path, to: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        SimFs::tick_op(&mut st, SimOp::Link, &[from, to])?;
        let node = st.names.get(from).cloned().ok_or_else(|| not_found(from))?;
        if st.names.contains_key(to) || st.dirs.contains(to) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{}", to.display()),
            ));
        }
        if !st.dirs.contains(&parent(to)) {
            return Err(not_found(&parent(to)));
        }
        SimFs::check_held(&mut st, 0, SimOp::Link, "link", to)?;
        st.names.insert(to.to_path_buf(), node.clone());
        SimFs::log_dir_op(
            &mut st,
            parent(to),
            DirOp::Link(from.to_path_buf(), to.to_path_buf(), node),
        );
        Ok(())
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        let mut st = lock(&self.state);
        SimFs::tick_op(&mut st, SimOp::Remove, &[path])?;
        let node = st.names.remove(path).ok_or_else(|| not_found(path))?;
        SimFs::log_dir_op(
            &mut st,
            parent(path),
            DirOp::Remove(path.to_path_buf(), node.clone()),
        );
        SimFs::bury(&mut st, &node);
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
            for l in &ops {
                apply_dir_op(durable_names, durable_dirs, &l.op);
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
        lock(&node).sync(st.fail_syncs)?;
        SimFs::note_file_sync(&mut st, &node);
        Ok(())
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

    /// Slice 046: the virtual clock, while a device is set.
    fn io_clock(&self) -> Option<Arc<dyn super::IoClock>> {
        let st = lock(&self.state);
        st.device
            .as_ref()
            .map(|d| Arc::clone(&d.clock) as Arc<dyn super::IoClock>)
    }

    /// Slice CE (C9c): no encode workers on the simulator.
    fn simulated(&self) -> bool {
        true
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
    /// Slice OPS-4: a link is a second name of the same file, in the running
    /// file system and in every crash image, and pending in its directory.
    #[test]
    fn a_hard_link_is_a_second_name_of_the_same_file() {
        let (fs, a, b) = (durable_db(), Path::new("/db/a"), Path::new("/db/b"));
        let mut f = fs.create(a).unwrap();
        f.append(b"synced").unwrap();
        f.sync().unwrap();
        fs.sync_dir(Path::new("/db")).unwrap();

        let ops = fs.mutating_ops();
        fs.hard_link(a, b).unwrap();
        assert_eq!(fs.mutating_ops(), ops + 1);
        assert_eq!(fs.pending_dir_ops(), ["link /db/a -> /db/b"]);
        let mut kept = [0; 2];
        for image in power_losses(&fs.fork(), 64, 4) {
            assert_eq!(image.read_all(a).unwrap(), b"synced");
            kept[usize::from(image.exists(b))] += 1;
        }
        assert!(kept[0] > 0 && kept[1] > 0, "{kept:?}");

        // Durable, it outlives the first name; the bytes stay shared, and
        // are held once.
        fs.sync_dir(Path::new("/db")).unwrap();
        f.append(b", more").unwrap();
        f.flush().unwrap();
        for fs in [fs.fork(), fs.crash(CrashKind::Process, &mut SimRng::new(1))] {
            assert_eq!(fs.read_all(b).unwrap(), b"synced, more");
            assert_eq!(fs.used_bytes(), 12);
            fs.sync_file(a).unwrap();
            fs.remove(a).unwrap();
            fs.sync_dir(Path::new("/db")).unwrap();
            assert_eq!(fs.used_bytes(), 12);
            let image = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(2));
            assert!(!image.exists(a));
            assert_eq!(image.read_all(b).unwrap(), b"synced, more");
        }
    }

    /// Slice OPS-4: a link that fails changes nothing.
    #[test]
    fn a_hard_link_that_fails_changes_nothing() {
        let (fs, a) = (durable_db(), Path::new("/db/a"));
        fs.create(a).unwrap().append(b"a").unwrap();
        fs.fail_next(SimOp::Link, any, io::ErrorKind::CrossesDevices, 1);
        let before = fs.list(Path::new("/db")).unwrap();
        let pending = fs.pending_dir_ops();
        for (from, to, kind) in [
            ("/db/a", "/db/b", io::ErrorKind::CrossesDevices),
            ("/db/none", "/db/b", io::ErrorKind::NotFound),
            ("/db/a", "/none/b", io::ErrorKind::NotFound),
            ("/db/a", "/db/a", io::ErrorKind::AlreadyExists),
            ("/db/a", "/db", io::ErrorKind::AlreadyExists),
        ] {
            let e = fs.hard_link(Path::new(from), Path::new(to)).unwrap_err();
            assert_eq!(e.kind(), kind, "{from} -> {to}");
        }
        assert_eq!(fs.list(Path::new("/db")).unwrap(), before);
        assert_eq!(fs.pending_dir_ops(), pending);
    }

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

    // -- Slice 031: more device behaviours ----------------------------------

    /// Slice 031: a fingerprint of crash images of a fixed history that
    /// exercises every slice 030 and 032 model path with the slice 031
    /// knobs off: every image's names and bytes, and the next draw of the
    /// generator after them (so an extra draw shows).
    fn knobs_off_fingerprint() -> u64 {
        fn mix(h: &mut u64, b: &[u8]) {
            for &x in b {
                *h ^= u64::from(x);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            *h ^= b.len() as u64;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
        fn image_into(h: &mut u64, fs: &SimFs) {
            let mut stack = vec![PathBuf::from("/")];
            while let Some(d) = stack.pop() {
                let Ok(names) = fs.list(&d) else { continue };
                for n in names {
                    let p = d.join(&n);
                    mix(h, p.to_string_lossy().as_bytes());
                    match fs.read_all(&p) {
                        Ok(b) => mix(h, &b),
                        Err(_) => stack.push(p),
                    }
                }
            }
        }
        let fs = SimFs::new();
        fs.set_zero_extend(true);
        fs.set_partial_process_writes(true);
        let db = Path::new("/db");
        fs.create_dir_all(&db.join("wal")).unwrap();
        fs.sync_dir(Path::new("/")).unwrap();
        fs.sync_dir(db).unwrap();
        let mut a = fs.create(&db.join("a")).unwrap();
        let mut b = fs.create(&db.join("wal/b")).unwrap();
        fs.sync_dir(db).unwrap();
        let fill = |n: usize, k: u8| -> Vec<u8> { (0..n).map(|i| (i as u8) ^ k).collect() };
        a.append(&fill(700, 1)).unwrap();
        a.sync().unwrap();
        for (i, n) in [300usize, 1500, 40, 5000, 513].into_iter().enumerate() {
            a.append(&fill(n, 2 + i as u8)).unwrap();
            a.flush().unwrap();
            b.append(&fill(n / 2 + 1, 9 + i as u8)).unwrap();
            b.flush().unwrap();
        }
        fs.set_fail_syncs(true);
        assert!(b.sync().is_err());
        fs.set_fail_syncs(false);
        b.append(&fill(900, 20)).unwrap();
        b.flush().unwrap();
        let mut c = fs.create(&db.join("c")).unwrap();
        c.append(&fill(1200, 30)).unwrap();
        c.sync().unwrap();
        fs.rename(&db.join("c"), &db.join("d")).unwrap();
        fs.remove(&db.join("a")).unwrap();
        fs.create_dir_all(&db.join("sub")).unwrap();
        let mut e = fs.create(&db.join("sub/e")).unwrap();
        e.append(&fill(64, 40)).unwrap();
        e.flush().unwrap();
        let mut g = fs.create(&db.join("wal/g")).unwrap();
        g.append(&fill(2000, 50)).unwrap();
        fs.cut_power_after(0);
        assert!(g.flush().is_err());

        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut rng = SimRng::new(31);
        for _ in 0..12 {
            image_into(&mut h, &fs.crash(CrashKind::PowerLoss, &mut rng));
        }
        for _ in 0..6 {
            let p = fs.crash(CrashKind::Process, &mut rng);
            image_into(&mut h, &p);
            image_into(&mut h, &p.crash(CrashKind::PowerLoss, &mut rng));
        }
        mix(&mut h, &rng.next_u64().to_le_bytes());
        h
    }

    /// With the slice 031 knobs off, crash images and the generator's draws
    /// are fixed. The fingerprint was first taken from the slice 030/032
    /// code (main at 000787d, `0xc908_b117_866b_3b1a`), proving the knobs,
    /// off, changed nothing; the review's M1 then changed the knobs-off
    /// model on purpose (a sector keeps a prefix of its write history), so
    /// it pins that model now.
    #[test]
    fn slice_031_knobs_off_change_no_draw_and_no_byte() {
        assert_eq!(knobs_off_fingerprint(), 0x53ba_c685_f9d8_af26);
    }

    /// Every slice 031 knob set and cleared again is off.
    #[test]
    fn slice_031_knobs_cleared_are_off() {
        let fs = SimFs::new();
        fs.set_reorder_dir_ops(true);
        fs.set_stale_reads(true);
        fs.set_evict(true);
        fs.set_torn_sectors(true);
        fs.set_page_tears(true);
        fs.set_reorder_dir_ops(false);
        fs.set_stale_reads(false);
        fs.set_evict(false);
        fs.set_torn_sectors(false);
        fs.set_page_tears(false);
        let k = lock(&fs.state).knobs;
        assert!(!(k.reorder || k.stale || k.evict || k.torn_sectors || k.page_tears));
    }

    /// A file `/db/<name>` created with `data` synced, whose entry is not
    /// synced.
    fn synced_unlinked(fs: &SimFs, name: &str, data: &[u8]) {
        let mut f = fs.create(&Path::new("/db").join(name)).unwrap();
        f.append(data).unwrap();
        f.sync().unwrap();
    }

    /// G3: without the knob a power loss keeps a prefix of a directory's
    /// operations; with it, each survives independently.
    #[test]
    fn reorder_keeps_directory_operations_independently() {
        let setup = |on: bool| {
            let fs = durable_db();
            fs.set_reorder_dir_ops(on);
            for n in ["a", "b", "c"] {
                synced_unlinked(&fs, n, n.as_bytes());
            }
            fs
        };
        let shapes = |fs: &SimFs, seed: u64| -> BTreeSet<String> {
            power_losses(fs, 512, seed)
                .iter()
                .map(|i| {
                    ["a", "b", "c"]
                        .iter()
                        .filter(|n| i.exists(&Path::new("/db").join(n)))
                        .copied()
                        .collect::<String>()
                })
                .collect()
        };
        let prefix = shapes(&setup(false), 40);
        for s in &prefix {
            assert!("abc".starts_with(s.as_str()), "not a prefix: {s:?}");
        }
        let any = shapes(&setup(true), 41);
        assert!(
            any.contains("c") && any.contains("b") && any.contains("ac"),
            "{any:?}"
        );
        assert_eq!(any.len(), 8, "every subset of three creates: {any:?}");
        // The data of a surviving entry is its synced data.
        for i in power_losses(&setup(true), 32, 42) {
            for n in ["a", "b", "c"] {
                if let Ok(b) = i.read_all(&Path::new("/db").join(n)) {
                    assert_eq!(b, n.as_bytes());
                }
            }
        }
    }

    /// G3: a rename moves only the file it moved when it was issued, so a
    /// rename whose source's create was lost moves nothing; a remove only
    /// affects the file it removed.
    #[test]
    fn reorder_respects_name_dependencies() {
        let fs = durable_db();
        synced_unlinked(&fs, "CURRENT", b"old");
        fs.sync_dir(Path::new("/db")).unwrap();
        fs.set_reorder_dir_ops(true);
        synced_unlinked(&fs, "CURRENT.tmp", b"new");
        fs.rename(Path::new("/db/CURRENT.tmp"), Path::new("/db/CURRENT"))
            .unwrap();
        synced_unlinked(&fs, "x", b"x1");
        fs.remove(Path::new("/db/x")).unwrap();
        synced_unlinked(&fs, "x", b"x2");
        let mut seen = BTreeSet::new();
        for i in power_losses(&fs, 256, 43) {
            let cur = i.read_all(Path::new("/db/CURRENT")).unwrap();
            let tmp = i.read_all(Path::new("/db/CURRENT.tmp")).ok();
            let x = i.read_all(Path::new("/db/x")).ok();
            // CURRENT is the old file or the new one, never gone; the new
            // one is under one name at most.
            assert!(cur == b"old" || cur == b"new", "{cur:?}");
            assert!(
                !(cur == b"new" && tmp.is_some()),
                "one file under two names"
            );
            assert!(x.is_none() || x.as_deref() == Some(b"x1") || x.as_deref() == Some(b"x2"));
            seen.insert((cur, tmp, x));
        }
        // The new CURRENT appears only with its create; the old survives a
        // kept create of the tmp without the rename.
        assert!(seen.iter().any(|(c, t, _)| c == b"new" && t.is_none()));
        assert!(
            seen.iter()
                .any(|(c, t, _)| c == b"old" && t.as_deref() == Some(b"new"))
        );
        assert!(seen.iter().any(|(_, _, x)| x.as_deref() == Some(b"x1")));
        assert!(seen.iter().any(|(_, _, x)| x.as_deref() == Some(b"x2")));
        assert!(seen.iter().any(|(_, _, x)| x.is_none()));
    }

    /// G3: a successful sync of a file may persist its own create: with the
    /// knob, a synced file's pending create survives more often than an
    /// unsynced one's (3/4 against 1/2).
    #[test]
    fn reorder_sync_may_persist_the_file_create() {
        let fs = durable_db();
        fs.set_reorder_dir_ops(true);
        synced_unlinked(&fs, "synced", b"s");
        let mut f = fs.create(Path::new("/db/handed")).unwrap();
        f.append(b"h").unwrap();
        f.flush().unwrap();
        let (mut s, mut h) = (0, 0);
        for i in power_losses(&fs, 400, 44) {
            s += u32::from(i.exists(Path::new("/db/synced")));
            h += u32::from(i.exists(Path::new("/db/handed")));
        }
        assert!(
            s > 260 && h < 240,
            "synced creates kept {s}, unsynced {h} of 400"
        );
        // `sync_file` marks it too.
        let fs = durable_db();
        fs.set_reorder_dir_ops(true);
        let mut f = fs.create(Path::new("/db/p")).unwrap();
        f.append(b"p").unwrap();
        f.flush().unwrap();
        fs.sync_file(Path::new("/db/p")).unwrap();
        let kept = power_losses(&fs, 400, 45)
            .iter()
            .filter(|i| i.exists(Path::new("/db/p")))
            .count();
        assert!(kept > 260, "{kept}");
    }

    /// G3: `pending_dir_ops` lists the pending operations in issue order,
    /// and `crash_keeping_dir_ops` keeps exactly a chosen subset.
    #[test]
    fn crash_keeping_dir_ops_keeps_the_chosen_subset() {
        let fs = durable_db();
        fs.create_dir_all(Path::new("/db/wal")).unwrap();
        synced_unlinked(&fs, "t", b"t");
        fs.rename(Path::new("/db/t"), Path::new("/db/u")).unwrap();
        let ops = fs.pending_dir_ops();
        assert_eq!(
            ops,
            vec![
                "mkdir /db/wal".to_owned(),
                "create /db/t".to_owned(),
                "rename /db/t -> /db/u".to_owned(),
            ]
        );
        let mut rng = SimRng::new(46);
        for mask in 0u32..8 {
            let img = fs.crash_keeping_dir_ops(|i| mask & (1 << i) != 0, &mut rng);
            assert_eq!(img.exists(Path::new("/db/wal")), mask & 1 != 0, "{mask:b}");
            let (create, rename) = (mask & 2 != 0, mask & 4 != 0);
            assert_eq!(
                img.exists(Path::new("/db/t")),
                create && !rename,
                "{mask:b}"
            );
            // The rename needs the create: alone it moves nothing.
            assert_eq!(img.exists(Path::new("/db/u")), create && rename, "{mask:b}");
            assert!(img.pending_dir_ops().is_empty());
        }
        assert!(fs.is_powered_off());
    }

    /// G4: with stale reads, a dropped region inside the new size reads as
    /// a deleted file's bytes at the same offsets, or random bytes; never
    /// synced bytes changed. Without, zeros.
    #[test]
    fn stale_reads_fill_dropped_regions() {
        // Slice 031 (review L1): stale bytes start at the block after the
        // durable length, so the synced part is one whole block.
        let p = Path::new("/db/x");
        let mut synced = vec![b'.'; 4096];
        synced[..6].copy_from_slice(b"synced");
        let setup = |on: bool| {
            let fs = durable_db();
            fs.set_stale_reads(on);
            synced_unlinked(&fs, "dead", &[0x77; 8192]);
            fs.remove(Path::new("/db/dead")).unwrap();
            let mut f = fs.create(p).unwrap();
            fs.sync_dir(Path::new("/db")).unwrap();
            f.append(&synced).unwrap();
            f.sync().unwrap();
            f.append(&[1u8; 600]).unwrap();
            f.flush().unwrap();
            f.append(&[2u8; 600]).unwrap();
            f.flush().unwrap();
            fs
        };
        let gap = 4096..4696usize;
        for i in power_losses(&setup(false), 64, 47) {
            let b = i.read_all(p).unwrap();
            assert!(b.starts_with(&synced));
            if b.len() > 4696 {
                assert!(b[gap.clone()].iter().all(|&x| x == 0 || x == 1));
            }
        }
        let (mut dead, mut random) = (false, false);
        for i in power_losses(&setup(true), 512, 48) {
            let b = i.read_all(p).unwrap();
            assert!(b.starts_with(&synced), "synced bytes changed");
            assert!(b.len() <= 5296);
            if b.len() == 5296 && b[gap.clone()].iter().all(|&x| x != 1) {
                let g = &b[gap.clone()];
                dead |= g.iter().all(|&x| x == 0x77);
                random |= g.iter().any(|&x| x != 0x77 && x != 0);
                assert!(
                    !g.iter().all(|&x| x == 0),
                    "a whole dropped write read zeros"
                );
            }
        }
        assert!(dead, "no dropped region read a deleted file's bytes");
        assert!(random, "no dropped region read random bytes");
    }

    /// G4: what a failed sync lost, in a block allocated after the last
    /// sync, reads as stale bytes after a power loss, and so does a zero
    /// extension; a lost write in a block a later sync made durable reads
    /// as zeros (review L1: no stale bytes below the durable length's
    /// block end).
    #[test]
    fn stale_reads_fill_lost_writes_and_extensions() {
        let p = Path::new("/db/x");
        let (fs, mut f) = durable_file(&[b'a'; 4096]);
        fs.set_stale_reads(true);
        f.append(&[5u8; 100]).unwrap();
        fs.fail_next(SimOp::Sync, any, io::ErrorKind::Other, 1);
        assert!(f.sync().is_err());
        f.append(b"!").unwrap();
        f.flush().unwrap();
        let mut stale = false;
        for i in power_losses(&fs, 32, 49) {
            let b = i.read_all(p).unwrap();
            assert!(b.len() <= 4197);
            assert!(b[..4096].iter().all(|&x| x == b'a'));
            if b.len() == 4197 && b[4196] == b'!' {
                stale |= b[4096..4196].iter().any(|&x| x != 0);
            }
            assert!(
                b.len() <= 4096 || !b[4096..].iter().take(100).all(|&x| x == 5),
                "lost bytes came back"
            );
        }
        assert!(stale, "lost bytes in a new block never read stale bytes");
        // The same lost write, then a sync that makes its block durable:
        // zeros, never stale.
        let (fs, mut f) = durable_file(b"abc");
        fs.set_stale_reads(true);
        f.append(&[5u8; 100]).unwrap();
        fs.fail_next(SimOp::Sync, any, io::ErrorKind::Other, 1);
        assert!(f.sync().is_err());
        f.append(b"!").unwrap();
        f.sync().unwrap();
        for i in power_losses(&fs, 16, 49) {
            let b = i.read_all(p).unwrap();
            assert_eq!(b.len(), 104);
            assert_eq!(&b[..3], b"abc");
            assert_eq!(b[103], b'!');
            assert!(
                b[3..103].iter().all(|&x| x == 0),
                "lost bytes below the block end"
            );
        }
        let (fs, mut f) = durable_file(&[b'a'; 4096]);
        fs.set_stale_reads(true);
        fs.set_zero_extend(true);
        f.append(&[9u8; 300]).unwrap();
        f.flush().unwrap();
        let mut stale = false;
        for i in power_losses(&fs, 64, 50) {
            let b = i.read_all(p).unwrap();
            assert!(b[..4096].iter().all(|&x| x == b'a'));
            stale |= b[4096..].iter().any(|&x| x != 0 && x != 9);
        }
        assert!(stale, "no extension read stale bytes");
    }

    /// G7: with eviction, a process image drops what a failed sync lost:
    /// cached, zeros, or cut off at the end; without, always cached.
    #[test]
    fn evict_drops_lost_pages_in_a_process_image() {
        let p = Path::new("/db/x");
        let run = |on: bool, seed: u64| -> Vec<u8> {
            let (fs, mut f) = durable_file(b"hello");
            fs.set_evict(on);
            f.append(b" world").unwrap();
            fs.fail_next(SimOp::Sync, any, io::ErrorKind::Other, 1);
            assert!(f.sync().is_err());
            fs.crash(CrashKind::Process, &mut SimRng::new(seed))
                .read_all(p)
                .unwrap()
        };
        for seed in 0..16 {
            assert_eq!(run(false, seed), b"hello world");
        }
        let seen: BTreeSet<Vec<u8>> = (0..64).map(|s| run(true, s)).collect();
        let want: BTreeSet<Vec<u8>> = [&b"hello world"[..], b"hello\0\0\0\0\0\0", b"hello"]
            .iter()
            .map(|b| b.to_vec())
            .collect();
        assert_eq!(seen, want);
        // A fork never evicts.
        let (fs, mut f) = durable_file(b"hello");
        fs.set_evict(true);
        f.append(b" world").unwrap();
        fs.set_fail_syncs(true);
        assert!(f.sync().is_err());
        assert_eq!(fs.fork().read_all(p).unwrap(), b"hello world");
    }

    /// G7: a lost write followed by a later one is never cut off, only
    /// zeroed; `evict_lost` evicts a running file system, knob or not.
    #[test]
    fn evict_lost_on_a_running_file_system() {
        let p = Path::new("/db/x");
        let mut seen = BTreeSet::new();
        for seed in 0..64 {
            let (fs, mut f) = durable_file(b"ab");
            f.append(b"cd").unwrap();
            fs.fail_next(SimOp::Sync, any, io::ErrorKind::Other, 1);
            assert!(f.sync().is_err());
            f.append(b"ef").unwrap();
            f.flush().unwrap();
            let ops = fs.mutating_ops();
            fs.evict_lost(&mut SimRng::new(seed));
            assert_eq!(fs.mutating_ops(), ops, "eviction is not an operation");
            let b = fs.read_all(p).unwrap();
            assert!(b == b"abcdef" || b == b"ab\0\0ef", "{b:?}");
            seen.insert(b);
            // A power loss still zeroes the lost write.
            for i in power_losses(&fs, 4, seed) {
                let c = i.read_all(p).unwrap();
                assert!(c.starts_with(b"ab\0\0") || c == b"ab", "{c:?}");
            }
        }
        assert_eq!(seen.len(), 2);
        // With nothing lost there is nothing to evict.
        let (fs, mut f) = durable_file(b"ab");
        f.append(b"cd").unwrap();
        f.flush().unwrap();
        assert_eq!(fs.evict_lost(&mut SimRng::new(1)), 0);
        assert_eq!(fs.read_all(p).unwrap(), b"abcd");
    }

    /// The sectors a power loss kept of a write of `len` bytes of 0xAB at
    /// offset 0: per `unit`, the count of 0xAB bytes at its head, and
    /// whether the rest of it is zeros.
    fn kept_heads(b: &[u8], len: usize, unit: usize) -> Vec<(usize, bool)> {
        let mut b = b.to_vec();
        b.resize(len, 0);
        b.chunks(unit)
            .map(|c| {
                let head = c.iter().take_while(|&&x| x == 0xAB).count();
                (head, c[head..].iter().all(|&x| x == 0))
            })
            .collect()
    }

    /// G14: with torn sectors a sector may keep a non-empty strict prefix;
    /// without, each sector is kept or dropped whole.
    #[test]
    fn torn_sectors_keep_a_prefix_of_a_sector() {
        let p = Path::new("/db/x");
        let setup = |on: bool| {
            let (fs, mut f) = durable_file(b"");
            fs.set_torn_sectors(on);
            f.append(&[0xAB; 2048]).unwrap();
            f.flush().unwrap();
            fs
        };
        for i in power_losses(&setup(false), 64, 51) {
            let b = i.read_all(p).unwrap();
            for (head, rest_zero) in kept_heads(&b, 2048, 512) {
                assert!(rest_zero && (head == 0 || head == 512), "{head}");
            }
        }
        let mut partial = false;
        for i in power_losses(&setup(true), 64, 52) {
            let b = i.read_all(p).unwrap();
            for (head, rest_zero) in kept_heads(&b, 2048, 512) {
                assert!(rest_zero, "only a prefix of a sector persists");
                partial |= head > 0 && head < 512;
            }
        }
        assert!(partial, "no sector tore inside itself");
    }

    /// G14: with page tears, 4 KiB pages are kept or dropped whole; with
    /// both knobs, each torn write draws its unit.
    #[test]
    fn page_tears_keep_whole_pages() {
        let p = Path::new("/db/x");
        let setup = |sectors: bool| {
            let (fs, mut f) = durable_file(b"");
            fs.set_page_tears(true);
            fs.set_torn_sectors(sectors);
            f.append(&[0xAB; 16384]).unwrap();
            f.flush().unwrap();
            fs
        };
        let mut split = false;
        for i in power_losses(&setup(false), 64, 53) {
            let b = i.read_all(p).unwrap();
            let pages = kept_heads(&b, 16384, 4096);
            for &(head, rest_zero) in &pages {
                assert!(rest_zero && (head == 0 || head == 4096), "{head}");
            }
            split |= pages.iter().any(|p| p.0 == 0) && pages.iter().any(|p| p.0 == 4096);
        }
        assert!(split, "no tear kept some pages and dropped others");
        let (mut sub_page, mut sub_sector) = (false, false);
        for i in power_losses(&setup(true), 128, 54) {
            let b = i.read_all(p).unwrap();
            for (head, _) in kept_heads(&b, 16384, 4096) {
                sub_page |= head % 4096 != 0;
            }
            for (head, rest_zero) in kept_heads(&b, 16384, 512) {
                assert!(rest_zero);
                sub_sector |= head > 0 && head < 512;
            }
        }
        assert!(
            sub_page && sub_sector,
            "both units drawn: {sub_page} {sub_sector}"
        );
    }

    /// The four knobs carry over to crash images and forks.
    #[test]
    fn slice_031_knobs_carry_over() {
        let fs = durable_db();
        fs.set_reorder_dir_ops(true);
        fs.set_stale_reads(true);
        fs.set_evict(true);
        fs.set_torn_sectors(true);
        fs.set_page_tears(true);
        for img in [
            fs.fork(),
            fs.fork().crash(CrashKind::Process, &mut SimRng::new(1)),
            fs.fork().crash(CrashKind::PowerLoss, &mut SimRng::new(2)),
        ] {
            let k = lock(&img.state).knobs;
            assert!(k.reorder && k.stale && k.evict && k.torn_sectors && k.page_tears);
        }
    }

    /// `full_rejections_on` counts the capacity's rejections by operation
    /// and path.
    #[test]
    fn full_rejections_are_counted_by_op_and_path() {
        let (fs, mut f) = durable_file(b"abc");
        fs.set_capacity(Some(4));
        let x = Path::new("/db/x");
        assert!(f.append(b"de").is_err());
        assert_eq!(fs.full_rejections_on(SimOp::Append, x), 1);
        assert_eq!(fs.full_rejections_on(SimOp::Append, Path::new("/db/y")), 0);
        fs.set_capacity(Some(2));
        let e = fs.rename(x, Path::new("/db/CURRENT")).unwrap_err();
        assert!(full(&e));
        assert_eq!(
            fs.full_rejections_on(SimOp::Rename, Path::new("/db/CURRENT")),
            1
        );
        assert_eq!(fs.full_rejections_on(SimOp::Rename, x), 0);
        assert_eq!(fs.full_rejections(), 2);
    }

    /// Slice 031 (review M1): two writes in one sector. The device writes
    /// the sector whole, so no power-loss image holds the second write's
    /// bytes while the first's are lost, with any tear mode; and every
    /// outcome the prefix rule allows occurs.
    #[test]
    fn a_later_write_in_a_sector_never_survives_an_earlier_lost_one() {
        let x = Path::new("/db/x");
        for (torn, page) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut seen = [false; 3]; // nothing, the first only, both
            for seed in 0..2000 {
                let (fs, mut f) = durable_file(&[7u8; 100]);
                fs.set_torn_sectors(torn);
                fs.set_page_tears(page);
                f.append(&[1u8; 150]).unwrap();
                f.flush().unwrap();
                f.append(&[2u8; 150]).unwrap();
                f.flush().unwrap();
                let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
                let b = img.read_all(x).unwrap();
                let at = |i: usize| b.get(i).copied().unwrap_or(0);
                assert!(
                    b[..100].iter().all(|&c| c == 7),
                    "seed {seed}: synced bytes"
                );
                let first_all = (100..250).all(|i| at(i) == 1);
                let second_any = (250..400).any(|i| at(i) == 2);
                assert!(
                    !second_any || first_all,
                    "torn {torn}, page {page}, seed {seed}: the second write's bytes survived \
                     while the first's were lost"
                );
                // A kept region is a prefix: no byte kept after a lost one.
                let kept: Vec<bool> = (100..400)
                    .map(|i| at(i) == if i < 250 { 1 } else { 2 })
                    .collect();
                let first_gap = kept.iter().position(|&k| !k).unwrap_or(kept.len());
                assert!(
                    kept[first_gap..].iter().all(|&k| !k),
                    "torn {torn}, page {page}, seed {seed}: bytes kept after a lost one"
                );
                let second_all = (250..400).all(|i| at(i) == 2);
                let first_any = (100..250).any(|i| at(i) == 1);
                seen[if second_all && first_all {
                    2
                } else if first_any {
                    1
                } else {
                    0
                }] = true;
            }
            assert!(
                seen.iter().all(|&s| s),
                "torn {torn}, page {page}: outcomes {seen:?}"
            );
        }
    }

    /// Slice 031 (review L1): stale bytes fill only blocks allocated after
    /// the last sync: `[durable_len, block end)` reads as written or zeros.
    #[test]
    fn stale_reads_start_at_the_next_block_after_the_durable_length() {
        let x = Path::new("/db/x");
        let mut stale = 0;
        for seed in 0..200 {
            let (fs, mut f) = durable_file(&[7u8; 700]);
            fs.set_stale_reads(true);
            f.append(&[9u8; 6000]).unwrap();
            f.flush().unwrap();
            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            let b = img.read_all(x).unwrap();
            for (i, &c) in b.iter().enumerate().take(4096).skip(700) {
                assert!(c == 0 || c == 9, "seed {seed}: byte {i} is {c:#x}, stale");
            }
            stale += usize::from(b.iter().skip(4096).any(|&c| c != 0 && c != 9));
        }
        assert!(stale > 0, "no image filled the next block with stale bytes");
    }

    /// Slice 031 (review L2, L5): a process image records which files
    /// eviction dropped pages of, and the firing counters count it.
    #[test]
    fn evicted_paths_name_the_files_eviction_dropped_pages_of() {
        let x = Path::new("/db/x");
        let before = SimFs::knob_firings()[2].1;
        let mut named = 0;
        for seed in 0..32 {
            let (fs, mut f) = durable_file(b"abc");
            fs.set_evict(true);
            f.append(b"defgh").unwrap();
            fs.set_fail_syncs(true);
            assert!(f.sync().is_err());
            fs.set_fail_syncs(false);
            assert!(fs.evicted_paths().is_empty());
            let img = fs.crash(CrashKind::Process, &mut SimRng::new(seed));
            let changed = img.read_all(x).unwrap() != b"abcdefgh";
            let paths = img.evicted_paths();
            assert_eq!(changed, paths == vec![x.to_path_buf()], "seed {seed}");
            named += usize::from(changed);
            let img = img.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            assert!(
                img.evicted_paths().is_empty(),
                "a power loss evicts nothing"
            );
        }
        assert!(named > 0);
        assert!(SimFs::knob_firings()[2].1 >= before + named as u64);
    }

    /// Slice 031 (ruling 1): `synced_len`, and `crash_tail_only` over crash
    /// chains with every tear mode: a crash changes a file only at or past
    /// its synced length; a fork, a file no crash made, and a rotted file
    /// are not "crash tail only".
    #[test]
    fn crash_tail_only_holds_for_crash_images_and_not_for_rot() {
        let x = Path::new("/db/x");
        let mut tails = 0;
        for seed in 0..64 {
            let (fs, mut f) = durable_file(&[7u8; 700]);
            fs.set_zero_extend(true);
            fs.set_stale_reads(true);
            fs.set_torn_sectors(true);
            fs.set_page_tears(true);
            fs.set_evict(true);
            f.append(&[9u8; 3000]).unwrap();
            f.flush().unwrap();
            if seed % 2 == 1 {
                fs.set_fail_syncs(true);
                assert!(f.sync().is_err());
                fs.set_fail_syncs(false);
            }
            assert_eq!(fs.synced_len(x), Some(700));
            assert!(
                !fs.crash_tail_only(x),
                "a running file system is no crash image"
            );
            assert!(!fs.fork().crash_tail_only(x), "a fork is no crash image");
            let written = fs.read_all(x).unwrap();
            let mut rng = SimRng::new(seed);
            let kind = if seed % 3 == 0 {
                CrashKind::Process
            } else {
                CrashKind::PowerLoss
            };
            let img = fs.crash(kind, &mut rng);
            assert!(img.crash_tail_only(x), "seed {seed}: {kind:?}");
            let img = img.crash(CrashKind::PowerLoss, &mut rng);
            assert!(img.crash_tail_only(x), "seed {seed}: then a power loss");
            tails += u32::from(img.read_all(x).unwrap() != written);
            assert!(!img.crash_tail_only(Path::new("/db/none")));
            img.rot(&mut rng, |p| p == x).unwrap();
            assert!(!img.crash_tail_only(x), "seed {seed}: a rotted file");
        }
        assert!(tails > 0, "no crash changed the tail");
    }
}
