//! The operations of the workloads, drawn before a run and kept in files. The files are mapped, so that
//! they do not count as memory that the program has allocated.
use crate::rows::{Key, Rng, fnv, key_of, mix};
use crate::system::{mmap, save};
use Kind::*;

pub struct Data {
    pub n: usize,
    /// The numbers of the loaded rows in the order of their keys.
    pub sorted: &'static [u32],
}
impl Data {
    pub fn open(n: usize, work: &str) -> Data {
        let d = Data {
            n,
            sorted: mmap(&format!("{work}/keys")),
        };
        assert!(d.sorted.len() == n);
        d
    }
}
/// Writes the order of the loaded keys to the file `keys`.
pub fn prep(n: usize, work: &str) {
    let mut v: Vec<(Key, u32)> = (0..n as u32).map(|j| (key_of(j), j)).collect();
    v.sort_unstable();
    assert!(
        v.windows(2).all(|w| w[0].0 < w[1].0),
        "two rows with one key"
    );
    save(
        &format!("{work}/keys"),
        &v.iter().map(|x| x.1).collect::<Vec<_>>(),
    );
}

#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(u8)]
pub enum Kind {
    Read,
    Update,
    Insert,
    Scan,
    /// A read, then an update of the same row, which reads it again.
    Rmw,
    /// Read of one of the last inserted rows; the number is the distance from the last one.
    Latest,
}
pub const KINDS: [Kind; 6] = [Read, Update, Insert, Scan, Rmw, Latest];
/// Kind 4 bits, length of a scan 8, number of the row 26, field of an update 26.
#[derive(Clone, Copy)]
pub struct Op(pub u64);
impl Op {
    fn new(k: Kind, len: usize, key: usize, field: usize) -> Op {
        assert!(len < 256 && key < 1 << 26 && field < 10);
        Op((k as u64) << 60 | (len as u64) << 52 | (key as u64) << 26 | field as u64)
    }
    #[inline]
    pub fn kind(self) -> Kind {
        KINDS[(self.0 >> 60) as usize]
    }
    #[inline]
    pub fn len(self) -> usize {
        (self.0 >> 52) as usize & 255
    }
    #[inline]
    pub fn key(self) -> u32 {
        (self.0 >> 26) as u32 & 0x3ff_ffff
    }
    #[inline]
    pub fn field(self) -> u8 {
        (self.0 & 15) as u8
    }
}
/// Ranks by Zipf 0.99 as YCSB draws them (`ZipfianGenerator`), also with its habit of leaving `items` in `eta`
/// as it was at the start when their number grows.
struct Zipf {
    items: f64,
    counted: u64,
    zetan: f64,
    eta: f64,
}
/// `ScrambledZipfianGenerator`: the sum for its 10 billion items, and that number.
const ZETAN: f64 = 26.46902820178302;
const ITEMS: u64 = 10_000_000_000;
impl Zipf {
    fn new(items: u64, zetan: Option<f64>) -> Zipf {
        let zetan = zetan.unwrap_or_else(|| (1..=items).map(|i| 1.0 / (i as f64).powf(0.99)).sum());
        let mut z = Zipf {
            items: items as f64,
            counted: items,
            zetan,
            eta: 0.0,
        };
        z.set_eta();
        z
    }
    fn set_eta(&mut self) {
        self.eta = (1.0 - (2.0 / self.items).powf(1.0 - 0.99))
            / (1.0 - (1.0 + 0.5f64.powf(0.99)) / self.zetan);
    }
    /// `nextLong(count)`.
    fn next(&mut self, count: u64, r: &mut Rng) -> u64 {
        if count > self.counted {
            self.zetan += (self.counted + 1..=count)
                .map(|i| 1.0 / (i as f64).powf(0.99))
                .sum::<f64>();
            self.counted = count;
            self.set_eta();
        }
        let u = r.unit();
        let uz = u * self.zetan;
        if uz < 1.0 {
            0
        } else if uz < 1.0 + 0.5f64.powf(0.99) {
            1
        } else {
            (count as f64 * (self.eta * u - self.eta + 1.0).powf(1.0 / (1.0 - 0.99))) as u64
        }
    }
}
/// Writes the list of operations of workload `w` to the file `ops`; the same for every engine.
pub fn draw(n: usize, w: &str, warm: usize, timed: usize, seed: u64, work: &str) {
    // The share of the first kind, and the second one, in the order of `createOperationGenerator`.
    let (share, first, other) = match w {
        "A" => (0.5, Read, Update),
        "B" => (0.95, Read, Update),
        "C" => (1.0, Read, Update),
        "D" => (0.95, Latest, Insert),
        "E" => (0.05, Insert, Scan),
        "F" => (0.5, Read, Rmw),
        _ => panic!("workload {w}"),
    };
    let (mut r, mut ins, count) = (Rng(mix(seed)), 0, warm + timed);
    // `CoreWorkload.init`: the rows, twice the insertions that are expected, and one: the generator's end is inclusive.
    let new = if w == "E" {
        (count as f64 * 0.05 * 2.0) as u64
    } else {
        0
    };
    let rows = n as u64 + new + 1;
    let mut popular = Zipf::new(ITEMS + 1, Some(ZETAN));
    // `SkewedLatestGenerator`: its first number of items is that of the last row.
    let mut latest = (w == "D").then(|| Zipf::new(n as u64 - 1, None));
    let mut v = vec![n as u64, warm as u64, timed as u64, 0];
    for _ in 0..count {
        let kind = if r.unit() < share { first } else { other };
        // `nextKeynum`: a row that is not inserted yet is drawn again.
        let mut row = || loop {
            let j = fnv(popular.next(ITEMS + 1, &mut r)) % rows;
            if j < (n + ins) as u64 {
                break j as usize;
            }
        };
        let op = match kind {
            Read => Op::new(kind, 1, row(), 0),
            Update | Rmw => {
                let k = row();
                Op::new(kind, 1, k, r.below(10))
            }
            Scan => {
                let k = row();
                Op::new(kind, 1 + r.below(100), k, 0)
            }
            Insert => {
                ins += 1;
                Op::new(kind, 1, n + ins - 1, 0)
            }
            Latest => Op::new(
                kind,
                1,
                latest.as_mut().unwrap().next((n + ins - 1) as u64, &mut r) as usize,
                0,
            ),
        };
        v.push(op.0);
    }
    v[3] = ins as u64;
    save(&format!("{work}/ops"), &v);
}
pub struct List {
    pub warm: usize,
    pub inserts: usize,
    pub ops: &'static [u64],
}
pub fn list(d: &Data, work: &str) -> List {
    let v: &[u64] = mmap(&format!("{work}/ops"));
    assert!(v[0] == d.n as u64 && v.len() as u64 == 4 + v[1] + v[2]);
    List {
        warm: v[1] as usize,
        inserts: v[3] as usize,
        ops: &v[4..],
    }
}
