//! Slice 024 (implementer tests): `SharedBuf`, bytes shared by a count kept
//! in the same allocation.
//!
//! - `adopt` takes over an `AlignedBuf` with room for the count past the
//!   bytes, with no copy: same address, same allocation size; it hands the
//!   buffer back unchanged when there is no room or the address is not
//!   aligned for the count.
//! - `copy_from` makes an allocation of the bytes rounded up to the count's
//!   alignment plus the count, at the alignment asked for.
//! - Clones share the allocation; the last drop frees it (checked under
//!   Miri by its leak and use-after-free detection); clones cross threads.

use std::sync::Arc;

use gluon_sys::{AlignedBuf, SharedBuf};

const W: usize = std::mem::size_of::<usize>();

fn pattern(len: usize, salt: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(29).wrapping_add(salt))
        .collect()
}

#[test]
fn adopt_keeps_the_allocation_and_the_bytes() {
    for len in [0usize, 1, 7, 8, 9, 15, 16, 100, 4095, 4096] {
        let framed = len + 16;
        let mut buf = AlignedBuf::zeroed(framed, 8).unwrap();
        buf[..len].copy_from_slice(&pattern(len, 3));
        buf[len..].fill(0xEE);
        let addr = buf.as_ptr();
        let s = SharedBuf::adopt(buf, len).expect("room for the count");
        assert_eq!(s.as_ptr(), addr, "len {len}: no copy");
        assert_eq!(s.len(), len);
        assert_eq!(s.is_empty(), len == 0);
        assert_eq!(s.alloc_len(), framed, "len {len}: the allocation's size");
        assert_eq!(s.align(), 8);
        assert_eq!(&*s, &pattern(len, 3)[..], "len {len}");
        assert_eq!(SharedBuf::ref_count(&s), 1);
    }
}

#[test]
fn adopt_hands_back_a_buffer_without_room() {
    for (alloc, len) in [
        (0usize, 0usize),
        (4, 0),
        (W - 1, 0),
        (16, 9),
        (20, 13),
        (8, 9),
    ] {
        let mut buf = AlignedBuf::zeroed(alloc, 8).unwrap();
        buf.fill(0x5A);
        let back = SharedBuf::adopt(buf, len).expect_err("no room for the count");
        assert_eq!(back.len(), alloc);
        assert!(back.iter().all(|&b| b == 0x5A), "handed back unchanged");
    }
    // Exactly enough room.
    let s = SharedBuf::adopt(AlignedBuf::zeroed(16 + W, 8).unwrap(), 9).unwrap();
    assert_eq!(s.alloc_len(), 16 + W);
    // A tail longer than 255 bytes.
    assert!(SharedBuf::adopt(AlignedBuf::zeroed(400, 8).unwrap(), 8).is_err());
}

#[test]
fn adopt_hands_back_an_unaligned_address() {
    // An alignment-1 allocation may be at an address the count cannot use;
    // whichever it is, the result is consistent with it.
    for _ in 0..16 {
        let buf = AlignedBuf::zeroed(64, 1).unwrap();
        let aligned = buf
            .as_ptr()
            .addr()
            .is_multiple_of(std::mem::align_of::<usize>());
        match SharedBuf::adopt(buf, 40) {
            Ok(s) => {
                assert!(aligned);
                assert_eq!(s.alloc_len(), 64);
                assert_eq!(s.align(), 1);
            }
            Err(b) => {
                assert!(!aligned);
                assert_eq!(b.len(), 64);
            }
        }
    }
}

#[test]
fn copy_from_sizes_and_aligns() {
    for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 1000, 4097] {
        for align in [1usize, 8, 64, 4096] {
            let src = pattern(len, len as u8);
            let s = SharedBuf::copy_from(&src, align).unwrap();
            assert_eq!(&*s, &src[..], "len {len} align {align}");
            assert_eq!(s.alloc_len(), len.next_multiple_of(W) + W, "len {len}");
            assert_eq!(s.align(), align.max(W));
            assert!(s.as_ptr().addr().is_multiple_of(align.max(W)));
        }
    }
    assert!(
        SharedBuf::copy_from(b"abc", 3).is_err(),
        "align not a power of two"
    );
}

#[test]
fn clones_share_and_the_last_drop_frees() {
    let mut buf = AlignedBuf::zeroed(116, 64).unwrap();
    buf[..100].copy_from_slice(&pattern(100, 1));
    let a = SharedBuf::adopt(buf, 100).unwrap();
    let b = a.clone();
    let c = b.clone();
    assert!(SharedBuf::ptr_eq(&a, &c));
    assert_eq!(SharedBuf::ref_count(&a), 3);
    drop(a);
    assert_eq!(SharedBuf::ref_count(&b), 2);
    drop(b);
    assert_eq!(&*c, &pattern(100, 1)[..]);
    assert_eq!(SharedBuf::ref_count(&c), 1);
    drop(c);

    let d = SharedBuf::copy_from(&pattern(33, 9), 1).unwrap();
    let e = d.clone();
    assert!(!SharedBuf::ptr_eq(
        &d,
        &SharedBuf::copy_from(&d, 1).unwrap()
    ));
    drop(d);
    assert_eq!(&*e, &pattern(33, 9)[..]);
}

#[test]
fn clones_cross_threads() {
    let s = SharedBuf::copy_from(&pattern(4096, 4), 64).unwrap();
    let shared = Arc::new(s.clone());
    let hs: Vec<_> = (0..4)
        .map(|t| {
            let mine = s.clone();
            let shared = Arc::clone(&shared);
            std::thread::spawn(move || {
                let mut sum = 0u64;
                for _ in 0..50 {
                    let c = shared.as_ref().clone();
                    sum += c.iter().map(|&b| u64::from(b)).sum::<u64>();
                    drop(c);
                }
                assert_eq!(&*mine, &pattern(4096, 4)[..], "thread {t}");
                sum
            })
        })
        .collect();
    let want: u64 = pattern(4096, 4).iter().map(|&b| u64::from(b)).sum::<u64>() * 50;
    for h in hs {
        assert_eq!(h.join().unwrap(), want);
    }
    drop(shared);
    assert_eq!(SharedBuf::ref_count(&s), 1);
}

/// Review L2: the last drop frees the allocation only after every other
/// clone's reads of it. Another thread reads a clone's bytes and drops it;
/// this thread waits, with a relaxed load, until it holds the last
/// reference, then drops it. Without the `Acquire` fence in `Drop`, the
/// free is not ordered after the other thread's reads, and Miri reports a
/// data race:
/// `PROPTEST_CASES=16 scripts/heavy cargo +nightly miri test -p gluon-sys --test shared_buf`.
#[test]
fn the_last_drop_is_ordered_after_other_clones_reads() {
    let want: u64 = pattern(256, 6).iter().map(|&b| u64::from(b)).sum();
    for _ in 0..8 {
        let s = SharedBuf::copy_from(&pattern(256, 6), 8).unwrap();
        let c = s.clone();
        let h = std::thread::spawn(move || {
            let sum: u64 = c.iter().map(|&b| u64::from(b)).sum();
            drop(c);
            sum
        });
        while SharedBuf::ref_count(&s) != 1 {
            std::thread::yield_now();
        }
        drop(s);
        assert_eq!(h.join().unwrap(), want);
    }
}
