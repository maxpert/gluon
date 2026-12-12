//! Slice 014 (WAL parity), requirement 5: `SimFs` models the three states a
//! written byte can be in (`fs::WritableFile`):
//!
//! 1. **in the process**: appended, not yet flushed. A process crash loses
//!    it, and other readers of the file do not see it;
//! 2. **handed to the OS**: flushed (or synced), not durable. A process
//!    crash keeps it; a power loss may lose it;
//! 3. **durable**: synced. Both crashes keep it.
//!
//! One `flush` is one OS write: what it hands over survives a power loss
//! whole, is lost, or tears by 512-byte sector, as one append did before.
//!
//! Two more rules, which existing tests written against the old model
//! (where `append` reached the OS) need:
//!
//! - A power cut scheduled on a `flush` or `sync` strikes after the
//!   hand-over: the call fails and its bytes are an unsynced write
//!   (`manifest_review1.rs`, `crafted_key_torn_append_never_reads_as_corruption`,
//!   cuts the manifest's sync and needs torn, whole and lost images).
//! - Dropping a writer hands what it still holds to the OS, as
//!   `std::io::BufWriter` does (`wal_decisions.rs`,
//!   `process_crash_inside_create_then_power_loss`, appends a header, drops
//!   the file and reads the header back). The engine never relies on it.
//!
//! `append` stays a mutating operation (a power cut fails it), as before.
//!
//! The model is specified here, through the public `SimFs` API only. Before
//! slice 014 every `append` went straight to the OS (state 2), so the tests
//! that need state 1 fail with a wrong result.

use std::path::Path;

use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng, WritableFile};

const DB: &str = "/db";

/// A file system with `/db` durable.
fn durable_db() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(Path::new(DB)).unwrap();
    fs.sync_dir(Path::new("/")).unwrap();
    fs
}

/// Creates `/db/{name}` with a durable directory entry.
fn file(fs: &SimFs, name: &str) -> Box<dyn WritableFile> {
    let f = fs.create(&Path::new(DB).join(name)).unwrap();
    fs.sync_dir(Path::new(DB)).unwrap();
    f
}

fn read(fs: &SimFs, name: &str) -> Vec<u8> {
    fs.read_all(&Path::new(DB).join(name))
        .unwrap_or_else(|e| panic!("read /db/{name}: {e}"))
}

fn power_losses(fs: &SimFs, n: usize, seed: u64) -> Vec<SimFs> {
    let mut rng = SimRng::new(seed);
    (0..n)
        .map(|_| fs.crash(CrashKind::PowerLoss, &mut rng))
        .collect()
}

/// Every byte of `got` is the byte of `data` at its offset or a zero (a
/// lost or torn write), and `got` is no longer than `data`.
fn assert_within(got: &[u8], data: &[u8], ctx: &str) {
    assert!(
        got.len() <= data.len(),
        "{ctx}: image has {} bytes, more than the {} written",
        got.len(),
        data.len()
    );
    for (i, (&g, &d)) in got.iter().zip(data).enumerate() {
        assert!(
            g == d || g == 0,
            "{ctx}: byte {i} is {g:#04x}, neither the written {d:#04x} nor zero"
        );
    }
}

/// State 1: appended bytes stay in the process. Readers of the file do not
/// see them, the writer counts them, and no crash image has them.
#[test]
fn appended_bytes_stay_in_the_process_until_flushed() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"hello").unwrap();
    f.append(b" world").unwrap();
    assert_eq!(f.len(), 11, "the writer counts bytes still in the process");
    assert_eq!(
        read(&fs, "x"),
        b"",
        "another reader sees bytes that were never handed to the OS"
    );
    assert_eq!(
        fs.open(&Path::new(DB).join("x")).unwrap().len(),
        0,
        "the file length includes bytes still in the process"
    );

    let img = fs.crash(CrashKind::Process, &mut SimRng::new(1));
    assert_eq!(
        read(&img, "x"),
        b"",
        "a process crash kept bytes that were still in the dead process"
    );
    for (i, img) in power_losses(&img, 16, 2).iter().enumerate() {
        assert_eq!(read(img, "x"), b"", "process crash then power loss {i}");
    }
}

/// The same with a power loss: bytes in the process never reach any image.
#[test]
fn a_power_loss_never_shows_bytes_that_stayed_in_the_process() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(&[9u8; 3000]).unwrap();
    for (i, img) in power_losses(&fs, 32, 3).iter().enumerate() {
        let got = read(img, "x");
        assert!(
            got.is_empty(),
            "power loss {i}: the image has {} bytes ({} of them written) that never left \
             the process",
            got.len(),
            got.iter().filter(|&&b| b == 9).count()
        );
    }
}

/// State 2: flushed bytes are visible to readers and survive a process
/// crash, stay pending in its image, and may be lost or torn by a power
/// loss.
#[test]
fn flushed_bytes_survive_a_process_crash_but_not_every_power_loss() {
    let data: Vec<u8> = (0..2000u32).map(|i| (i % 251) as u8 + 1).collect();
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(&data[..700]).unwrap();
    f.append(&data[700..]).unwrap();
    f.flush().unwrap();
    assert_eq!(
        read(&fs, "x"),
        data,
        "flushed bytes are visible to a reader"
    );
    // Nothing left in the process: a second flush changes nothing.
    f.flush().unwrap();
    assert_eq!(read(&fs, "x"), data, "after an empty flush");
    assert_eq!(f.len(), data.len() as u64);

    let img = fs.crash(CrashKind::Process, &mut SimRng::new(4));
    assert_eq!(
        read(&img, "x"),
        data,
        "a process crash lost bytes that were handed to the OS"
    );
    // Twice: a process crash of the image keeps them too.
    let img2 = img.crash(CrashKind::Process, &mut SimRng::new(5));
    assert_eq!(read(&img2, "x"), data, "second process crash");

    for (name, base) in [
        ("power loss", &fs),
        ("process crash, then power loss", &img),
    ] {
        let mut lost = false;
        for (i, img) in power_losses(base, 64, 6).iter().enumerate() {
            let got = read(img, "x");
            assert_within(&got, &data, &format!("{name} {i}"));
            lost |= got != data;
        }
        assert!(
            lost,
            "{name}: flushed but unsynced bytes survived all 64 power losses"
        );
    }
}

/// State 3: synced bytes survive both crashes. `sync` hands over what is
/// still in the process first, with or without an earlier `flush`.
#[test]
fn synced_bytes_survive_both_crashes() {
    for flush_first in [false, true] {
        let ctx = format!("flush before sync: {flush_first}");
        let fs = durable_db();
        let mut f = file(&fs, "x");
        f.append(b"durable ").unwrap();
        f.append(&[5u8; 1500]).unwrap();
        if flush_first {
            f.flush().unwrap();
        }
        f.sync().unwrap();
        let mut want = b"durable ".to_vec();
        want.extend_from_slice(&[5u8; 1500]);
        assert_eq!(read(&fs, "x"), want, "{ctx}: reader after sync");

        let img = fs.crash(CrashKind::Process, &mut SimRng::new(7));
        assert_eq!(read(&img, "x"), want, "{ctx}: process crash");
        for (i, img) in power_losses(&fs, 32, 8).iter().enumerate() {
            assert_eq!(read(img, "x"), want, "{ctx}: power loss {i}");
        }
        for (i, img) in power_losses(&img, 16, 9).iter().enumerate() {
            assert_eq!(read(img, "x"), want, "{ctx}: process crash, power loss {i}");
        }
    }
}

/// The three states in one file: a synced prefix, a flushed middle and a
/// tail still in the process.
#[test]
fn three_states_in_one_file() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"SYNCED|").unwrap();
    f.sync().unwrap();
    f.append(b"FLUSHED|").unwrap();
    f.flush().unwrap();
    f.append(b"IN-PROCESS").unwrap();
    assert_eq!(f.len(), 25);
    assert_eq!(
        read(&fs, "x").escape_ascii().to_string(),
        "SYNCED|FLUSHED|",
        "a reader sees exactly the bytes handed to the OS"
    );

    let img = fs.crash(CrashKind::Process, &mut SimRng::new(10));
    assert_eq!(
        read(&img, "x"),
        b"SYNCED|FLUSHED|",
        "process crash: synced and flushed bytes kept, in-process bytes lost"
    );
    let mut flushed_lost = false;
    for (i, img) in power_losses(&fs, 64, 11).iter().enumerate() {
        let got = read(img, "x");
        assert!(got.starts_with(b"SYNCED|"), "power loss {i}: synced prefix");
        assert_within(&got, b"SYNCED|FLUSHED|", &format!("power loss {i}"));
        flushed_lost |= got != b"SYNCED|FLUSHED|";
    }
    assert!(flushed_lost, "flushed bytes survived all 64 power losses");
}

/// One flush is one OS write: two appends handed over by one flush, inside
/// one sector, survive a power loss together or not at all. Two flushes
/// are two writes, which a power loss may keep out of order (the control,
/// which shows that the seeds are enough to see the difference).
///
/// The control's two flushes sit in different 512-byte sectors: a sector
/// keeps a prefix of its own write history (a device writes the page-cache
/// sector whole, slice 031 M1), so "b without a" inside one sector cannot
/// happen, while sector 1 surviving without sector 0 can.
#[test]
fn one_flush_is_one_os_write() {
    let a = [b'a'; 10];
    let b = [b'b'; 10];
    let mut ab = a.to_vec();
    ab.extend_from_slice(&b);

    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(&a).unwrap();
    f.append(&b).unwrap();
    f.flush().unwrap();
    for (i, img) in power_losses(&fs, 128, 12).iter().enumerate() {
        let got = read(img, "x");
        assert!(
            got.is_empty() || got == ab,
            "power loss {i}: one flush of two appends tore into {:?}",
            got.escape_ascii().to_string()
        );
    }

    // `a` padded to fill sector 0 exactly, so `b` starts sector 1.
    let a_sector = [b'a'; 512];
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(&a_sector).unwrap();
    f.flush().unwrap();
    f.append(&b).unwrap();
    f.flush().unwrap();
    let mut b_without_a = vec![0u8; a_sector.len()];
    b_without_a.extend_from_slice(&b);
    let out_of_order = power_losses(&fs, 128, 12)
        .iter()
        .filter(|img| read(img, "x") == b_without_a)
        .count();
    assert!(
        out_of_order > 0,
        "control: two flushes in different sectors never persisted out of \
         order in 128 power losses"
    );
}

/// A flush with bytes to hand over is a mutating operation, and a power
/// cut scheduled on it strikes after the hand-over, as the machine stopping
/// between the `write(2)` and the return: the call fails, and its bytes
/// reached the OS as one unsynced write, which a power loss may keep, tear
/// or lose. (The harshest reading of "the machine stopped mid-call"; the
/// failed write was never acknowledged, so either outcome is allowed for
/// it.)
#[test]
fn a_power_cut_on_a_flush_strikes_after_the_hand_over() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"kept").unwrap();
    f.sync().unwrap();
    f.append(b" in flight").unwrap();
    let before = fs.mutating_ops();
    fs.cut_power_after(0);
    assert!(
        f.flush().is_err(),
        "a flush with bytes to hand over succeeded after the power cut"
    );
    assert!(fs.is_powered_off());
    assert_eq!(fs.mutating_ops(), before, "a failed flush is not counted");
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(13));
    assert_eq!(
        read(&img, "x").escape_ascii().to_string(),
        "kept in flight",
        "the cut flush did not hand its bytes over"
    );
    let mut lost = false;
    let mut kept = false;
    for (i, img) in power_losses(&fs, 64, 18).iter().enumerate() {
        let got = read(img, "x");
        assert!(got.starts_with(b"kept"), "power loss {i}: synced prefix");
        assert_within(&got, b"kept in flight", &format!("power loss {i}"));
        lost |= got.len() == 4;
        kept |= got == b"kept in flight";
    }
    assert!(
        lost && kept,
        "the cut flush's bytes are not an unsynced write"
    );
}

/// The same for a sync: a power cut scheduled on it strikes after the
/// hand-over and before anything is durable.
#[test]
fn a_power_cut_on_a_sync_strikes_after_the_hand_over() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"kept").unwrap();
    f.sync().unwrap();
    f.append(b" in flight").unwrap();
    fs.cut_power_after(0);
    assert!(f.sync().is_err(), "a sync succeeded after the power cut");
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(19));
    assert_eq!(
        read(&img, "x").escape_ascii().to_string(),
        "kept in flight",
        "the cut sync did not hand its bytes over"
    );
    let mut lost = false;
    let mut kept = false;
    for (i, img) in power_losses(&fs, 64, 20).iter().enumerate() {
        let got = read(img, "x");
        assert!(got.starts_with(b"kept"), "power loss {i}: synced prefix");
        assert_within(&got, b"kept in flight", &format!("power loss {i}"));
        lost |= got.len() == 4;
        kept |= got == b"kept in flight";
    }
    assert!(
        lost && kept,
        "the cut sync made its bytes durable or never wrote them"
    );
}

/// Once the power is off, nothing more reaches the OS: a later flush or
/// sync fails and hands nothing over.
#[test]
fn after_the_power_is_off_nothing_is_handed_over() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"kept").unwrap();
    f.flush().unwrap();
    fs.cut_power();
    assert!(f.append(b" never").is_err(), "append after the power cut");
    assert!(f.sync().is_err(), "sync after the power cut");
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(21));
    assert_eq!(read(&img, "x"), b"kept");
}

/// Dropping a writer hands what it still holds to the OS (best effort, as
/// `std::io::BufWriter` does), without making it durable. The engine never
/// relies on it; slice 007's `process_crash_inside_create_then_power_loss`
/// does (`append`, then `drop`, then the bytes are read back).
#[test]
fn dropping_a_writer_hands_its_bytes_to_the_os() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"dropped").unwrap();
    drop(f);
    assert_eq!(read(&fs, "x"), b"dropped", "reader after the drop");
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(22));
    assert_eq!(read(&img, "x"), b"dropped", "process crash after the drop");
    assert!(
        power_losses(&fs, 64, 23)
            .iter()
            .any(|i| read(i, "x").len() < 7),
        "dropped bytes survived all 64 power losses: the drop synced them"
    );
}

/// Dropping a writer after its process crashed changes nothing.
#[test]
fn dropping_a_writer_of_a_crashed_process_hands_nothing_over() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"lost").unwrap();
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(24));
    drop(f);
    assert_eq!(read(&img, "x"), b"");
}

/// A flush with bytes to hand over counts as one mutating operation.
#[test]
fn a_flush_is_one_mutating_operation() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"one").unwrap();
    f.append(b"two").unwrap();
    let before = fs.mutating_ops();
    f.flush().unwrap();
    assert_eq!(
        fs.mutating_ops(),
        before + 1,
        "a flush of buffered bytes is one mutating operation"
    );
}

/// A crashed process cannot hand anything over afterwards: its writer
/// fails, and the image does not change.
#[test]
fn a_writer_of_a_crashed_process_hands_nothing_to_the_image() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"before").unwrap();
    f.flush().unwrap();
    f.append(b" after").unwrap();
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(14));
    assert!(f.flush().is_err(), "a writer of a crashed process flushed");
    assert!(f.sync().is_err(), "a writer of a crashed process synced");
    drop(f);
    assert_eq!(read(&img, "x"), b"before");
}

/// A failed sync still hands the bytes to the OS (the `write(2)` succeeded,
/// the `fsync` did not): readers and a process crash see them, and a power
/// loss loses them for good (slice 001's 13c model).
#[test]
fn a_failed_sync_hands_over_and_loses_the_bytes() {
    let fs = durable_db();
    let mut f = file(&fs, "x");
    f.append(b"hello").unwrap();
    f.sync().unwrap();
    f.append(b" world").unwrap();
    fs.set_fail_syncs(true);
    assert!(f.sync().is_err());
    fs.set_fail_syncs(false);
    assert_eq!(read(&fs, "x"), b"hello world", "reader after a failed sync");
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(15));
    assert_eq!(read(&img, "x"), b"hello world", "process crash");
    for (i, img) in power_losses(&fs, 16, 16).iter().enumerate() {
        // Nothing durable follows the lost bytes, so the file ends there.
        assert_eq!(read(img, "x"), b"hello", "power loss {i}");
    }
}

/// `Fs::sync_file` makes durable what was handed over, whoever wrote it;
/// bytes still in a writer are not the file system's to sync.
#[test]
fn sync_file_covers_what_was_handed_over() {
    let fs = durable_db();
    let p = Path::new(DB).join("x");
    let mut f = file(&fs, "x");
    f.append(b"handed").unwrap();
    f.flush().unwrap();
    f.append(b" kept-in-process").unwrap();
    fs.sync_file(&p).unwrap();
    for (i, img) in power_losses(&fs, 16, 17).iter().enumerate() {
        assert_eq!(read(img, "x"), b"handed", "power loss {i}");
    }
}
