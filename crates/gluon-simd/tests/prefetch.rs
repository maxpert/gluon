//! Slice 024, `gluon_simd::prefetch_read`: a read prefetch hint that is
//! safe for any pointer value and never changes memory or results.
//!
//! - Every line of a buffer, and each byte of a line, at every offset,
//!   leaves the buffer's bytes unchanged.
//! - Pointers that must never be dereferenced (null, dangling, one past the
//!   end, freed, unaligned, unmapped, the top of the address space) do not
//!   fault: a prefetch never faults on aarch64 (`prfm`) or x86-64
//!   (`prefetcht0`), and does nothing elsewhere.
//! - It is generic over the pointee, zero-sized types included.
//!
//! A fault would kill the test process (`SIGSEGV`), which the harness
//! reports as a failed run.

use std::hint::black_box;
use std::ptr;

use gluon_simd::prefetch_read;

/// A deterministic byte pattern.
fn pattern(len: usize, salt: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(salt) ^ (i >> 8) as u8)
        .collect()
}

#[test]
fn every_byte_of_a_buffer_leaves_it_unchanged() {
    for len in [
        0usize, 1, 15, 16, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 65536,
    ] {
        let buf = pattern(len, len as u8);
        let want = buf.clone();
        let base = buf.as_ptr();
        for i in 0..=len {
            // `i == len` is one past the end, which is a valid pointer to
            // form but not to read.
            prefetch_read(base.wrapping_add(i));
        }
        assert_eq!(buf, want, "len {len}: a prefetch changed the buffer");
        let sum: u64 = buf.iter().map(|&b| u64::from(b)).sum();
        let want_sum: u64 = want.iter().map(|&b| u64::from(b)).sum();
        assert_eq!(sum, want_sum, "len {len}");
    }
}

#[test]
fn a_mutated_buffer_reads_its_new_bytes_after_a_prefetch() {
    // A prefetch must not leave a stale view: write, prefetch, read.
    let mut buf = pattern(4096, 7);
    for round in 0..64u8 {
        let at = (usize::from(round) * 67) % buf.len();
        buf[at] = buf[at].wrapping_add(round).wrapping_add(1);
        prefetch_read(buf.as_ptr().wrapping_add(at));
        prefetch_read(&buf[at] as *const u8);
        let want = buf[at];
        assert_eq!(black_box(&buf)[at], want, "round {round}");
    }
}

#[test]
fn pointers_that_must_not_be_read_do_not_fault() {
    let addrs: [usize; 12] = [
        0,
        1,
        7,
        64,
        4095,
        4096,
        0x1000_0000,
        0xDEAD_BEEF,
        0x0000_7FFF_FFFF_F000,
        0x0000_DEAD_0000_0000,
        usize::MAX / 2,
        usize::MAX,
    ];
    for a in addrs {
        // Made without provenance: never valid to read, valid to prefetch.
        prefetch_read(ptr::without_provenance::<u8>(a));
        prefetch_read(ptr::without_provenance::<u64>(a & !7));
        prefetch_read(ptr::without_provenance::<[u8; 128]>(a));
    }
    prefetch_read(ptr::null::<u8>());
    prefetch_read(ptr::null::<[u64; 16]>());
    prefetch_read(ptr::NonNull::<u128>::dangling().as_ptr().cast_const());
}

#[test]
fn freed_and_unaligned_pointers_do_not_fault() {
    let (p, q) = {
        let v = pattern(8192, 3);
        let b = Box::new([9u64; 32]);
        (v.as_ptr(), &*b as *const [u64; 32])
    };
    // Both allocations are freed here; the addresses may be unmapped.
    for i in [0usize, 1, 63, 64, 4096, 8191, 8192, 1 << 20] {
        prefetch_read(p.wrapping_add(i));
    }
    prefetch_read(q);
    // Unaligned for the pointee type.
    let buf = pattern(256, 11);
    for off in 1..16 {
        prefetch_read(buf.as_ptr().wrapping_add(off).cast::<u64>());
        prefetch_read(buf.as_ptr().wrapping_add(off).cast::<u128>());
    }
    assert_eq!(buf, pattern(256, 11));
}

#[test]
fn generic_over_the_pointee() {
    let x = 0x0123_4567_89AB_CDEFu64;
    let arr = [1u32; 64];
    let unit = ();
    let s = String::from("prefetch");
    prefetch_read(&x as *const u64);
    prefetch_read(&arr as *const [u32; 64]);
    prefetch_read(arr.as_ptr());
    prefetch_read(&unit as *const ());
    prefetch_read(&s as *const String);
    prefetch_read(s.as_ptr());
    assert_eq!(x, 0x0123_4567_89AB_CDEF);
    assert!(arr.iter().all(|&a| a == 1));
    assert_eq!(s, "prefetch");
}

#[test]
fn many_prefetches_from_many_threads() {
    let buf = std::sync::Arc::new(pattern(1 << 16, 5));
    let want = pattern(1 << 16, 5);
    let hs: Vec<_> = (0..4)
        .map(|t| {
            let buf = std::sync::Arc::clone(&buf);
            std::thread::spawn(move || {
                for round in 0..8 {
                    for i in (t * 16..buf.len()).step_by(64 + round) {
                        prefetch_read(buf.as_ptr().wrapping_add(i));
                    }
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(*buf, want);
}
