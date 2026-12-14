//! Slice 046, §12 ruling 4 (applied after the §9 bench): in adaptive mode
//! the gate counts and measures foreground I/O but does not limit it;
//! forced limits still do. Implementer's regression test.

mod aio_util;

use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use gluon_storage::fs::gate::{ControlConfig, GatedFs, IoClass, with_class};
use gluon_storage::fs::{Fs, SimDevice};

use aio_util::{BlockFs, PAGE, sim_with, wait_until, within, write_table_file};

fn table() -> PathBuf {
    PathBuf::from("/t/000001.gtb")
}

/// 8 foreground reads held inside the file system, on a fresh adaptive
/// gate (Startup, `T` = 1): all 8 got their permits, none waits.
#[test]
fn adaptive_foreground_is_counted_not_limited() {
    let sim = sim_with(SimDevice::mac());
    write_table_file(&sim, &table(), 16);
    let b = BlockFs::new(Arc::new(sim));
    let g = Arc::new(GatedFs::new(b.arc(), ControlConfig::default()));
    let offsets: Vec<u64> = (0..8).map(|p| p * PAGE).collect();
    b.blocker.arm(&offsets);
    let hs: Vec<_> = (0..8u64)
        .map(|p| {
            let g = Arc::clone(&g);
            thread::spawn(move || {
                let f = g.open(&table()).unwrap();
                let mut buf = vec![0u8; PAGE as usize];
                with_class(IoClass::Foreground, || f.read_exact_at(p * PAGE, &mut buf)).unwrap();
                assert_eq!(buf[0], p as u8);
            })
        })
        .collect();
    let blocker = Arc::clone(&b.blocker);
    wait_until("8 foreground reads inside", move || blocker.held() == 8);
    let s = g.stats();
    assert!(s.target < 8, "fixture: T is already 8 or more: {s:?}");
    assert_eq!((s.fg.in_flight, s.fg.waiting), (8, 0), "{s:?}");
    b.blocker.release();
    within("the reads", move || {
        for h in hs {
            h.join().unwrap();
        }
    });
    let s = g.stats();
    assert_eq!((s.fg.ops, s.fg.waits, s.fg.in_flight), (8, 0, 0), "{s:?}");
}

/// Forced limits still limit the foreground: at `T` = 2 a third read
/// waits while two are held.
#[test]
fn forced_limits_still_limit_the_foreground() {
    let sim = sim_with(SimDevice::mac());
    write_table_file(&sim, &table(), 16);
    let b = BlockFs::new(Arc::new(sim));
    let g = Arc::new(GatedFs::new(b.arc(), ControlConfig::default()));
    g.force_limits(Some((2, 1)));
    b.blocker.arm(&[0, PAGE]);
    let read = |p: u64| {
        let g = Arc::clone(&g);
        thread::spawn(move || {
            let f = g.open(&table()).unwrap();
            let mut buf = vec![0u8; PAGE as usize];
            with_class(IoClass::Foreground, || f.read_exact_at(p * PAGE, &mut buf)).unwrap();
        })
    };
    let mut hs = vec![read(0), read(1)];
    let blocker = Arc::clone(&b.blocker);
    wait_until("2 inside", move || blocker.held() == 2);
    hs.push(read(2));
    let g2 = Arc::clone(&g);
    wait_until("a foreground waiter", move || g2.stats().fg.waiting == 1);
    b.blocker.release();
    within("the reads", move || {
        for h in hs {
            h.join().unwrap();
        }
    });
    assert_eq!(g.stats().fg.waits, 1, "{:?}", g.stats());
}
