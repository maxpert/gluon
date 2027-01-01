//! The rows of YCSB: keys, fields and their bytes, and the random numbers behind them.

pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        mix(self.0)
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---- The rows ----

/// 64-bit FNV hash of the eight bytes of a number (`Utils.fnvhash64`).
#[inline]
pub fn fnv(mut v: u64) -> u64 {
    let mut h = 0xCBF29CE484222325u64;
    for _ in 0..8 {
        h = (h ^ (v & 255)).wrapping_mul(1099511628211);
        v >>= 8;
    }
    (h as i64).unsigned_abs()
}
/// Up to 23 bytes; unused ones are 0, so keys compare as their bytes do.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Key {
    b: [u8; 24],
    n: u8,
}
impl std::ops::Deref for Key {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.b[..self.n as usize]
    }
}
/// The key of row `j` (`CoreWorkload.buildKeyName` with hashed order and no padding).
#[inline]
pub fn key_of(j: u32) -> Key {
    let (mut h, mut d, mut n) = (fnv(j as u64), [0u8; 20], 0);
    loop {
        d[n] = b'0' + (h % 10) as u8;
        n += 1;
        h /= 10;
        if h == 0 {
            break;
        }
    }
    let mut k = Key {
        b: [0; 24],
        n: 4 + n as u8,
    };
    k.b[..4].copy_from_slice(b"user");
    for i in 0..n {
        k.b[4 + i] = d[n - 1 - i];
    }
    k
}
pub const FIELD: usize = 100;
/// The order in which Java's HashMap gives field0 to field9, and so their order in a row of the binding.
pub const ORDER: [u8; 10] = [1, 0, 7, 6, 9, 8, 3, 2, 5, 4];
/// Bytes of a row: for each field the length of its name, the name, the length of its value, the value.
pub const ROW: usize = 10 * (4 + 6 + 4 + FIELD);
/// Values that operation `i` of a list writes have the number `WRITTEN + i`; those of loaded row `j` have `j`.
pub const WRITTEN: u64 = 1 << 32;
/// The bytes of a field, as db_bench of RocksDB makes them with compression_ratio 0.5 (`CompressibleString`):
/// 50 random bytes from 0 to 126, twice. Each value of each field has its own.
#[inline]
pub fn field(value: u64, f: u8, out: &mut [u8]) {
    let mut r = Rng(mix((value << 4) | f as u64));
    let (a, b) = out.split_at_mut(FIELD / 2);
    for c in a.chunks_mut(6) {
        let mut x = r.next();
        for o in c {
            let y = x as u128 * 127;
            *o = (y >> 64) as u8;
            x = y as u64;
        }
    }
    b.copy_from_slice(a);
}
/// A whole new row (`serializeValues` of the RocksDB binding).
#[inline]
pub fn row(value: u64, out: &mut Vec<u8>) {
    out.clear();
    for f in ORDER {
        out.extend_from_slice(&6u32.to_be_bytes());
        out.extend_from_slice(b"field");
        out.push(b'0' + f);
        out.extend_from_slice(&(FIELD as u32).to_be_bytes());
        let at = out.len();
        out.resize(at + FIELD, 0);
        field(value, f, &mut out[at..]);
    }
}
/// Calls `see` with the number of each field and the place of its value; panics if this is not a row.
#[inline]
pub fn fields(v: &[u8], mut see: impl FnMut(u8, std::ops::Range<usize>)) {
    let int = |at: usize| u32::from_be_bytes(v[at..at + 4].try_into().unwrap()) as usize;
    let mut at = 0;
    while at < v.len() {
        let name = &v[at + 4..at + 4 + int(at)];
        assert!(
            name.len() == 6 && &name[..5] == b"field",
            "wrong value: no field"
        );
        at += 4 + name.len();
        let l = int(at);
        at += 4;
        see(name[5] - b'0', at..at + l);
        at += l;
    }
}
