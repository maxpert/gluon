//! Slice 044a review gaps (implementer's tests, fix round 1).
//!
//! - **M1, a resident page inside a read is served from the cache**
//!   ([`a_cached_page_changed_on_disk_inside_a_whole_group_read_keeps_its_cached_bytes`],
//!   [`a_cached_page_changed_on_disk_inside_a_value_cluster_keeps_its_cached_bytes`]):
//!   a page cached (its verified bytes), then changed on disk, then moved
//!   again by a coalesced read (a whole-group read, a value cluster) that
//!   needs it: the `get` returns the cached bytes' value, never the disk's,
//!   and the page is not admitted again.
//! - **M11, a failed whole-group read admits nothing**
//!   ([`a_failed_whole_group_read_leaves_the_key_page_out_too`]): when a
//!   run page the value needs is bad, the `get` is `Corruption` and the key
//!   page, though it verified, is not resident either (ruling 2).
//! - **The point read's copies (mixed regression)**
//!   ([`an_aligned_uncached_read_lands_in_the_callers_buffer`]): an
//!   uncached `StdFs` `read_exact_at` of whole aligned blocks into an
//!   aligned buffer is one OS read straight into that buffer (no bounce
//!   buffer, no copy); unaligned reads keep their bytes, and a read past
//!   the end is `UnexpectedEof` with no OS read.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;

use std::io;
use std::path::PathBuf;

use gluon_storage::Error;
use gluon_storage::fs::StdFs;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::ValueLoc;

use g3d_util::PageClass2;
use g5_util::{
    G5Cache, GAPS, PS, big_runs, is_run, keys_where, needed_pages, run_get, show, small_runs,
    want_of,
};

/// The value `key` must read as at `MAX_SEQ`.
fn want(fx: &g5_util::Fixture, key: &[u8]) -> Vec<u8> {
    want_of(&fx.entries, key, MAX_SEQ)
        .unwrap_or_else(|| panic!("test bug: no entry for {}", show(key)))
        .2
}

/// The run offset of the value's first byte (`ValueLoc::Run`'s `start`).
fn run_start(v: &ValueLoc) -> u32 {
    match *v {
        ValueLoc::Run { start, .. } => start,
        _ => panic!("test bug: not a run value"),
    }
}

/// M1, whole-group read: in a group of run `g + 1` read whole for a run
/// key, the value's first page `j` (not the group's last run page) is
/// resident with its verified bytes and the first byte of the value is
/// flipped on disk. The read moves the whole group, `j` included; the
/// value comes from the cache.
#[test]
fn a_cached_page_changed_on_disk_inside_a_whole_group_read_keeps_its_cached_bytes() {
    for g in [1u8, 4] {
        let r = u32::from(g) + 1;
        let base = small_runs(r as usize);
        let donor = base.donor();
        let groups = base.groups_with_run(u64::from(r));
        let mut cases = 0;
        for (o, k) in keys_where(&base, is_run) {
            if !groups.contains(&o) {
                continue;
            }
            let found = base.locate(&k, MAX_SEQ).found.unwrap();
            let p = found.group.page;
            let j = needed_pages(&found)[0];
            if j >= p + r {
                continue;
            }
            cases += 1;
            let at = u64::from(p + 1) * PS + u64::from(run_start(&found.value));
            assert_eq!(
                at / PS,
                u64::from(j),
                "test bug: the flipped byte is on page {j}"
            );
            let fx = base.flipped(at, 0x5a);
            let ctx = format!(
                "{}: group {o}, page {j} cached then changed, gap {g}",
                fx.name
            );
            let mut cache = G5Cache::new();
            donor.seed(&mut cache, [(j, PageClass2::Run)]);
            let got = run_get(&fx, &mut cache, &k, MAX_SEQ, g, &ctx);
            assert_eq!(
                got.reads,
                vec![(p, u64::from(r) + 1)],
                "{ctx}: the read is the whole group, page {j} inside it"
            );
            match &got.result {
                Ok(Some(_)) => {}
                other => panic!(
                    "{ctx}: get {}: want the value, got {:?}",
                    show(&k),
                    other.as_ref().map(|f| f.map(|f| f.seq))
                ),
            }
            assert!(
                got.value == want(&fx, &k),
                "{ctx}: get {} returned the disk's bytes, not the cached page's",
                show(&k)
            );
            assert!(
                !got.inserts
                    .iter()
                    .any(|&(q, c, _)| q == j && c == PageClass2::Run),
                "{ctx}: the resident page {j} was admitted again from the read"
            );
            if cases >= 8 {
                break;
            }
        }
        assert!(cases >= 2, "{}: test bug: {cases} cases", base.name);
    }
}

/// M1, value cluster: a run value on at least three pages, its key page
/// resident (so the value is read in clusters), its second page resident
/// with its verified bytes and changed on disk. At gaps 1 and 4 the value's
/// missing pages form one cluster that moves the resident page too; the
/// value comes from the cache.
#[test]
fn a_cached_page_changed_on_disk_inside_a_value_cluster_keeps_its_cached_bytes() {
    let base = big_runs();
    let donor = base.donor();
    for g in [1u8, 4] {
        let mut cases = 0;
        for (o, k) in keys_where(&base, is_run) {
            let found = base.locate(&k, MAX_SEQ).found.unwrap();
            let need = needed_pages(&found);
            if need.len() < 3 {
                continue;
            }
            cases += 1;
            let p = found.group.page;
            let b = need[1];
            let fx = base.flipped(u64::from(b) * PS + 7, 0xa5);
            let ctx = format!(
                "{}: group {o}, value page {b} cached then changed, gap {g}",
                fx.name
            );
            let mut cache = G5Cache::new();
            donor.seed(&mut cache, [(p, PageClass2::Key), (b, PageClass2::Run)]);
            let got = run_get(&fx, &mut cache, &k, MAX_SEQ, g, &ctx);
            assert_eq!(
                got.reads,
                vec![(need[0], need.len() as u64)],
                "{ctx}: one cluster over the value's pages, page {b} inside it"
            );
            match &got.result {
                Ok(Some(_)) => {}
                other => panic!(
                    "{ctx}: get {}: want the value, got {:?}",
                    show(&k),
                    other.as_ref().map(|f| f.map(|f| f.seq))
                ),
            }
            assert!(
                got.value == want(&fx, &k),
                "{ctx}: get {} returned the disk's bytes, not the cached page's",
                show(&k)
            );
            assert!(
                !got.inserts
                    .iter()
                    .any(|&(q, c, _)| q == b && c == PageClass2::Run),
                "{ctx}: the resident page {b} was admitted again from the read"
            );
            if cases >= 8 {
                break;
            }
        }
        assert!(cases >= 2, "{}: test bug: {cases} cases", base.name);
    }
}

/// M11: in a group of run `g + 1` (read whole), a run key's first value
/// page is bad. The `get` is `Corruption`, and nothing of the read is
/// resident: not the bad page, and not the key page, which verified.
#[test]
fn a_failed_whole_group_read_leaves_the_key_page_out_too() {
    for g in GAPS {
        let r = u32::from(g) + 1;
        let base = small_runs(r as usize);
        let groups = base.groups_with_run(u64::from(r));
        let mut cases = 0;
        for (o, k) in keys_where(&base, is_run) {
            if !groups.contains(&o) {
                continue;
            }
            let found = base.locate(&k, MAX_SEQ).found.unwrap();
            let p = found.group.page;
            let q = needed_pages(&found)[0];
            cases += 1;
            let at = u64::from(p + 1) * PS + u64::from(run_start(&found.value));
            let fx = base.flipped(at, 0x10);
            let ctx = format!("{}: group {o}, needed page {q} bad, gap {g}", fx.name);
            let mut cache = G5Cache::new();
            let got = run_get(&fx, &mut cache, &k, MAX_SEQ, g, &ctx);
            assert_eq!(
                got.reads,
                vec![(p, u64::from(r) + 1)],
                "{ctx}: the read is the whole group"
            );
            assert!(
                matches!(got.result, Err(Error::Corruption(_))),
                "{ctx}: get {}: want Corruption, got {:?}",
                show(&k),
                got.result.as_ref().map(|f| f.map(|f| f.seq))
            );
            assert!(
                !cache.holds(p, PageClass2::Key),
                "{ctx}: the key page {p} is resident after the failed whole-group read"
            );
            assert!(
                cache.resident().is_empty() && got.inserts.is_empty(),
                "{ctx}: the failed read admitted {:?}",
                got.inserts
            );
            if cases >= 8 {
                break;
            }
        }
        assert!(cases >= 2, "{}: test bug: {cases} cases", base.name);
    }
}

/// A fresh directory under `$TMPDIR`, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("gluon-044a-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The point read's scratch is aligned to 4 KiB and reads whole pages, so
/// the uncached `StdFs` must read it in place: one OS read whose buffer is
/// the caller's, of exactly the range. Before the fix every `read_exact_at`
/// read into a buffer of its own and copied (the `mixed` regression's
/// memcpy). Unaligned reads still read through a buffer of their own and
/// return the file's bytes.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn an_aligned_uncached_read_lands_in_the_callers_buffer() {
    use gluon_sys::{AlignedBuf, Alignment, record_preads};
    let dir = TempDir::new("direct");
    let path = dir.0.join("0000000000000001.gtb");
    let want: Vec<u8> = (0..16 * 4096u32)
        .map(|i| (i * 7 + i / 4096) as u8)
        .collect();
    let fs = StdFs::uncached_with_alignment(Alignment {
        offset: 4096,
        memory: 4096,
    })
    .unwrap();
    let mut w = fs.create(&path).unwrap();
    w.append(&want).unwrap();
    w.sync().unwrap();
    drop(w);
    let f = fs.open(&path).unwrap();

    // Aligned: in place, one OS read of exactly the range.
    for (page, pages) in [(0u64, 1usize), (3, 2), (5, 11), (15, 1)] {
        let ctx = format!("{pages} page(s) at page {page}");
        let mut buf = AlignedBuf::zeroed(pages * 4096, 4096).unwrap();
        let (r, recs) = record_preads(|| f.read_exact_at(page * 4096, &mut buf));
        r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let off = page as usize * 4096;
        assert!(buf[..] == want[off..off + pages * 4096], "{ctx}: bytes");
        assert_eq!(recs.len(), 1, "{ctx}: OS reads {recs:?}");
        assert_eq!(
            (recs[0].addr, recs[0].offset, recs[0].len),
            (buf.as_ptr() as usize, page * 4096, pages * 4096),
            "{ctx}: the OS read is not straight into the caller's buffer"
        );
    }

    // Past the end: `UnexpectedEof`, no OS read.
    let mut buf = AlignedBuf::zeroed(2 * 4096, 4096).unwrap();
    let (r, recs) = record_preads(|| f.read_exact_at(15 * 4096, &mut buf));
    assert_eq!(
        r.map_err(|e| e.kind()).err(),
        Some(io::ErrorKind::UnexpectedEof)
    );
    assert!(recs.is_empty(), "a read past the end issued {recs:?}");

    // Unaligned (address, offset or length): the file's bytes.
    let mut big = AlignedBuf::zeroed(3 * 4096 + 1, 4096).unwrap();
    for (off, len, at) in [
        (4096u64, 4096usize, 1usize),
        (100, 4096, 0),
        (4096, 1000, 0),
    ] {
        let ctx = format!("{len} B at {off} into buffer byte {at}");
        let b = &mut big[at..at + len];
        f.read_exact_at(off, b)
            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
        assert!(*b == want[off as usize..off as usize + len], "{ctx}: bytes");
    }
}
