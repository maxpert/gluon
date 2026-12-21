//! Slice 033 (WAL v2), review round 1, finding M1: a stale record from an
//! older inode must not prove damage in an unsynced tail
//! (`the design notes`, "Review round 1 amendment").
//!
//! The shape: a power loss leaves a gap in the tail of segment X (a lost
//! write before kept ones). Recovery stops at the gap, and the seal
//! rewrites X's recovered prefix into a fresh inode, so the old inode, with
//! the records after the gap still in it, is freed. The next segment's
//! unsynced records are lost in a second power loss, and with stale reads
//! (ext4 `data=writeback`, `SimFs::set_stale_reads`) the dropped region
//! reads back as the old inode's bytes: valid records of X, whose
//! `synced_end` lies past the new segment's first bad record. Before the
//! amendment they counted as proof that synced bytes were damaged, and the
//! paranoid open refused a torn tail. Each record is now bound to its
//! segment by seed (`SEED_WAL_HEAD ^ N`, `SEED_WAL ^ N`, N the segment's
//! number from its file name), so X's records (segment 1) never verify in
//! segment 2.
//!
//! Two tests: one through `Db` (two power losses, paranoid opens) and one
//! at the WAL API (`find_chain`, `Chain::tail_damaged`, `recover`).
//!
//! Seeds: `GLUON_CRASH_SEEDS` sets the count (defaults 300 and 400), and
//! `GLUON_CRASH_SEED=n` replays one seed. Every failure names its seed.

use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::wal::{WalWriter, find_chain, recover, seal_recovered, segment_path};
use gluon_storage::{Db, Error, Options, WriteBatch};

/// `GLUON_CRASH_SEED` (replay one) or `GLUON_CRASH_SEEDS` (how many,
/// default `default`).
fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = std::env::var("GLUON_CRASH_SEED") {
        return vec![s.trim().parse().expect("GLUON_CRASH_SEED must be a u64")];
    }
    let n = std::env::var("GLUON_CRASH_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_CRASH_SEEDS must be a u64")
        })
        .unwrap_or(default);
    (0..n).collect()
}

/// Default options with `paranoid_checks` on.
fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.paranoid_checks = true;
    o
}

fn key(i: u32) -> Vec<u8> {
    format!("k{i:05}").into_bytes()
}

fn put(db: &Db, i: u32, tag: u8, sync: bool) {
    let mut b = WriteBatch::new();
    b.put(&key(i), &[tag; 300]);
    db.write(&b, sync).unwrap();
}

/// The first of the synced writes (`k00000..k00009`, `[b'a'; 300]`)
/// that `db` does not serve, if any.
fn missing_synced(db: &Db) -> Option<String> {
    (0..10).find_map(|i| match db.get(&key(i)) {
        Ok(Some(v)) if v == [b'a'; 300] => None,
        other => Some(format!(
            "synced write k{i:05}: {:?}",
            other.map(|v| v.map(|v| v.len()))
        )),
    })
}

/// M1 through `Db`, default options with `paranoid_checks` on and stale
/// reads on: 10 sync-acked puts and 50 unsynced ones, a power loss and a
/// reopen; 50 more unsynced puts, a power loss and a reopen. Neither
/// reopen may refuse (no write after the last sync is proven synced), and
/// both serve every synced write. Before the amendment the second reopen
/// refused in 227 of 300 seeds.
#[test]
fn m1_stale_records_of_an_older_inode_never_refuse_a_reopen() {
    let mut failures = Vec::new();
    let mut refusals = 0;
    let all = seeds(300);
    for &seed in &all {
        let mut rng = SimRng::new(seed);
        let fs = SimFs::new();
        fs.set_stale_reads(true);
        let db = Db::open(Arc::new(fs.clone()), Path::new("/db"), opts())
            .unwrap_or_else(|e| panic!("seed {seed}: first open: {e}"));
        for i in 0..10 {
            put(&db, i, b'a', true);
        }
        for i in 10..60 {
            put(&db, i, b'a', false);
        }
        let img = fs.crash(CrashKind::PowerLoss, &mut rng);
        drop(db);
        img.set_stale_reads(true);
        let db = match Db::open(Arc::new(img.clone()), Path::new("/db"), opts()) {
            Ok(db) => db,
            Err(e) => {
                refusals += u32::from(matches!(e, Error::Corruption(_)));
                failures.push(format!("seed {seed}: first reopen: {e}"));
                continue;
            }
        };
        if let Some(m) = missing_synced(&db) {
            failures.push(format!("seed {seed}: after the first reopen, {m}"));
            continue;
        }
        for i in 100..150 {
            put(&db, i, b'b', false);
        }
        let img2 = img.crash(CrashKind::PowerLoss, &mut rng);
        drop(db);
        img2.set_stale_reads(true);
        match Db::open(Arc::new(img2.clone()), Path::new("/db"), opts()) {
            Ok(db) => {
                if let Some(m) = missing_synced(&db) {
                    failures.push(format!("seed {seed}: after the second reopen, {m}"));
                }
            }
            Err(e) => {
                refusals += u32::from(matches!(e, Error::Corruption(_)));
                failures.push(format!("seed {seed}: second reopen: {e}"));
            }
        }
    }
    let shown: Vec<&String> = failures.iter().take(10).collect();
    assert!(
        failures.is_empty(),
        "{} of {} seeds failed ({refusals} refusals with Corruption); the first: {shown:#?}",
        failures.len(),
        all.len()
    );
}

/// A one-put batch body: key `k{i:05}`, a 300-byte value of `tag`.
fn body(tag: u8, i: u64) -> Vec<u8> {
    let key = format!("k{i:05}");
    let mut b = 1u32.to_le_bytes().to_vec();
    b.push(1); // put
    b.push(0); // keyspace
    b.push(key.len() as u8);
    b.extend_from_slice(&[0xAC, 0x02]); // varint 300
    b.extend_from_slice(key.as_bytes());
    b.extend_from_slice(&[tag; 300]);
    b
}

/// M1 at the WAL API. The old tail X (segment 1): records 1..=10 synced,
/// then 11..=60 handed to the OS; a power loss dropped record 11 but kept
/// the later ones (a gap: record 11's bytes zeroed). Recovery stops at 11,
/// the seal replaces X's inode (which goes to the graveyard with records
/// 12..=60 in it), and segment 2 starts at seq 11. Segment 2's records are
/// never synced past its header; a power loss drops them and, with stale
/// reads, the dropped region may read as X's bytes. No sync ever covered a
/// record of segment 2, so whenever it is the tail, `tail_damaged` is
/// false; and recovery returns records 1..=10, then only a prefix of
/// segment 2's own records (never one of X's). Before the amendment, 395
/// of 400 seeds read as damaged.
#[test]
fn m1_stale_records_of_an_older_inode_prove_nothing_at_the_wal_api() {
    let dir = Path::new("/db");
    // X's bytes, built by the writer on a scratch file system.
    let scratch = SimFs::new();
    let sfs: Arc<dyn Fs> = Arc::new(scratch.clone());
    sfs.create_dir_all(&dir.join("wal")).unwrap();
    let mut w = WalWriter::create(&sfs, dir, 1, 0, 0, 1).unwrap();
    for i in 1..=10 {
        w.append(i, &body(b'a', i)).unwrap();
    }
    w.sync().unwrap();
    let mut starts = vec![];
    for i in 11..=60 {
        starts.push(w.len());
        w.append(i, &body(b'a', i)).unwrap();
    }
    w.sync().unwrap();
    drop(w);
    let mut x = scratch.read_all(&segment_path(dir, 1)).unwrap();
    x[starts[0] as usize..starts[1] as usize].fill(0);

    let mut failures = Vec::new();
    let mut tried = 0;
    let all = seeds(400);
    for &seed in &all {
        let sim = SimFs::new();
        sim.set_stale_reads(true);
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        fs.create_dir_all(&dir.join("wal")).unwrap();
        fs.sync_dir(Path::new("/")).unwrap();
        fs.sync_dir(dir).unwrap();
        let mut f = fs.create(&segment_path(dir, 1)).unwrap();
        f.append(&x).unwrap();
        f.sync().unwrap();
        drop(f);
        fs.sync_dir(&dir.join("wal")).unwrap();
        let rec = recover(&fs, dir, 0).unwrap();
        assert_eq!(rec.records.len(), 10, "seed {seed}: fixture: X's prefix");
        let end = seal_recovered(&fs, dir, rec.tail.unwrap()).unwrap();
        let mut w = WalWriter::create(&fs, dir, 2, 1, end, 11).unwrap();
        for i in 11..=60 {
            w.append(i, &body(b'b', i)).unwrap();
        }
        drop(w); // never synced past the header
        let mut rng = SimRng::new(seed);
        let img = sim.crash(CrashKind::PowerLoss, &mut rng);
        let ifs: Arc<dyn Fs> = Arc::new(img.clone());
        let chain = match find_chain(&ifs, dir, 0) {
            Ok(c) => c,
            Err(e) => {
                failures.push(format!("seed {seed}: find_chain: {e}"));
                continue;
            }
        };
        if chain.tail() != Some(2) {
            continue;
        }
        tried += 1;
        match chain.tail_damaged(|_| {}) {
            Ok(false) => {}
            Ok(true) => failures.push(format!(
                "seed {seed}: segment 2's unsynced tail reads as damaged"
            )),
            Err(e) => failures.push(format!("seed {seed}: tail_damaged: {e}")),
        }
        match recover(&ifs, dir, 0) {
            Ok(r) => {
                let ok = r.records.len() >= 10
                    && r.records.iter().enumerate().all(|(k, (seq, b))| {
                        let i = k as u64 + 1;
                        *seq == i && *b == body(if i <= 10 { b'a' } else { b'b' }, i)
                    });
                if !ok {
                    failures.push(format!(
                        "seed {seed}: recovered {} records, not X's 10 then a prefix of \
                         segment 2's own",
                        r.records.len()
                    ));
                }
            }
            Err(e) => failures.push(format!("seed {seed}: recover: {e}")),
        }
    }
    assert!(
        tried * 2 >= all.len() || all.len() < 10,
        "fixture: segment 2 is the tail in only {tried} of {} seeds",
        all.len()
    );
    let shown: Vec<&String> = failures.iter().take(10).collect();
    assert!(
        failures.is_empty(),
        "{} failures over {tried} seeds with segment 2 as the tail; the first: {shown:#?}",
        failures.len()
    );
}
