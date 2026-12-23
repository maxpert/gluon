//! Checks the primitives of a level against their definitions (`--cfg simdlz_internal`).

use super::{Simd, OFFSETS_OVERRUN};

struct Xs(u64);
impl Xs {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Runs every check; the number of cases, or what differs.
///
/// # Safety
/// The CPU supports the level `S`.
#[inline(always)]
pub(crate) unsafe fn run<S: Simd>() -> Result<u64, String> {
    let mut x = Xs(0x9E37_79B9_7F4A_7C15);
    let mut cases = 0;

    // Copies between ranges at every distance, overlapping both ways: all loads come first.
    let base: Vec<u8> = (0..160).map(|_| x.next() as u8).collect();
    for from in 0..=96usize {
        for (wide, len) in [(false, 16usize), (true, 32)] {
            let (mut got, mut want) = (base.clone(), base.clone());
            want.copy_within(from..from + len, 48);
            let p = got.as_mut_ptr();
            // SAFETY: both ranges are inside the 160 bytes.
            unsafe {
                if wide {
                    S::copy32(p.add(48), p.add(from));
                } else {
                    S::copy16(p.add(48), p.add(from));
                }
            }
            if got != want {
                return Err(format!("copy of {len} bytes from {from} to 48"));
            }
            cases += 1;
        }
    }

    // Offsets of 12 bits: any number of them, with and without bytes before them.
    const EMPTY: u16 = 0xEEEE;
    for n in 0..=70usize {
        for before in [2usize, 3, 7, 16, 40] {
            let offs: Vec<u16> = (0..n).map(|_| x.next() as u16 & 0xFFF).collect();
            let mut packed: Vec<Vec<u8>> = offs
                .chunks(2)
                .map(|p| match *p {
                    [a, b] => ((a as u32) << 12 | b as u32).to_le_bytes()[..3].to_vec(),
                    _ => (p[0] << 4).to_le_bytes().to_vec(),
                })
                .collect();
            packed.push((0..before).map(|_| x.next() as u8).collect());
            packed.reverse();
            let src = packed.concat();
            let mut out = vec![EMPTY; n + OFFSETS_OVERRUN + 4];
            let ends = (src.as_ptr_range(), out.as_mut_ptr_range());
            // SAFETY: src is readable, and out has room for n values and the overrun.
            unsafe { S::offsets12(ends.0.end, ends.0.start, n, ends.1.end) };
            for (i, &o) in offs.iter().enumerate() {
                if u16::from_le(out[out.len() - 1 - i]) != o {
                    return Err(format!("12-bit offset {i} of {n}, {before} bytes before"));
                }
            }
            if out[..4] != [EMPTY; 4] {
                return Err(format!("{n} 12-bit offsets: a write past the overrun"));
            }
            cases += 1;
        }
    }
    Ok(cases)
}
