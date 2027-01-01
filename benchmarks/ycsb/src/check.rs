//! What is done with the rows that come back.
use crate::ops::{Data, Kind::*, List, Op};
use crate::rows::{FIELD, Key, ORDER, WRITTEN, field, fields, key_of};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

/// Sees every read of one thread. A timed run has [`Bytes`]; the checks are the others.
pub trait Eye {
    /// A read starts: at most `limit` rows from key `k` on; `one`: this row alone.
    fn start(&mut self, k: &Key, limit: usize, one: bool);
    fn row(&mut self, k: &[u8], v: &[u8]);
    fn end(&mut self);
    /// Rows so far, and the sum of their bytes.
    fn seen(&self) -> (u64, u64);
    /// Operation `i` of the list has written: `field` of row `j`, or the whole row.
    fn wrote(&mut self, j: u32, field: Option<u8>, i: usize);
}
/// The sum of all bytes: reads each of them.
#[inline(never)]
pub fn byte_sum(b: &[u8]) -> u64 {
    b.iter().map(|&x| x as u32).sum::<u32>() as u64
}
/// Reads every byte, and counts the rows: no row may be missing.
pub struct Bytes<'a> {
    d: &'a Data,
    from: Key,
    limit: usize,
    got: usize,
    rows: u64,
    sum: u64,
}
impl<'a> Bytes<'a> {
    pub fn new(d: &'a Data) -> Self {
        Bytes {
            d,
            from: key_of(0),
            limit: 0,
            got: 0,
            rows: 0,
            sum: 0,
        }
    }
}
impl Eye for Bytes<'_> {
    #[inline]
    fn start(&mut self, k: &Key, limit: usize, _: bool) {
        (self.from, self.limit, self.got) = (*k, limit, 0);
    }
    #[inline]
    fn row(&mut self, k: &[u8], v: &[u8]) {
        self.sum = self.sum.wrapping_add(byte_sum(k) + byte_sum(v));
        self.got += 1;
    }
    #[inline]
    fn end(&mut self) {
        // Fewer only for a range that starts among the last rows.
        assert!(
            self.got == self.limit
                || self.limit > 1 && self.from > key_of(self.d.sorted[self.d.n - self.limit]),
            "{} rows of {} from {:?}",
            self.got,
            self.limit,
            self.from
        );
        self.rows += self.got as u64;
    }
    fn seen(&self) -> (u64, u64) {
        (self.rows, self.sum)
    }
    fn wrote(&mut self, _: u32, _: Option<u8>, _: usize) {}
}
/// Whether field `f` of the row `v`, at `at`, is that of value `value`.
pub fn is(v: &[u8], at: std::ops::Range<usize>, value: u64, f: u8) -> bool {
    let mut want = [0u8; FIELD];
    field(value, f, &mut want);
    v[at] == want[..]
}
pub fn text(k: &[u8]) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(k)
}
/// The row must be made of exactly these values, field by field, in the order of the binding.
pub fn exact(v: &[u8], want: &[u64; 10], k: &[u8]) {
    let mut n = 0;
    fields(v, |f, at| {
        assert!(
            n < 10 && f == ORDER[n] && is(v, at, want[f as usize], f),
            "wrong value of key {}, field {f}",
            text(k)
        );
        n += 1;
    });
    assert!(n == 10, "wrong value of key {}: {n} fields", text(k));
}
/// One thread: exactly the rows of a sorted map.
pub struct Model {
    map: BTreeMap<Key, [u64; 10]>,
    want: std::vec::IntoIter<(Key, [u64; 10])>,
    rows: u64,
}
impl Model {
    pub fn new(n: usize) -> Self {
        let map = (0..n as u32).map(|j| (key_of(j), [j as u64; 10])).collect();
        Model {
            map,
            want: vec![].into_iter(),
            rows: 0,
        }
    }
}
impl Eye for Model {
    fn start(&mut self, k: &Key, limit: usize, one: bool) {
        self.want = self
            .map
            .range(*k..)
            .take(limit)
            .filter(|x| !one || x.0 == k)
            .map(|(a, b)| (*a, *b))
            .collect::<Vec<_>>()
            .into_iter();
    }
    fn row(&mut self, k: &[u8], v: &[u8]) {
        let (wk, want) = self.want.next().expect("a row too many");
        assert!(k == &*wk, "key {} for {}", text(k), text(&wk));
        exact(v, &want, k);
        self.rows += 1;
    }
    fn end(&mut self) {
        assert!(self.want.next().is_none(), "a row is missing");
    }
    fn seen(&self) -> (u64, u64) {
        (self.rows, 0)
    }
    fn wrote(&mut self, j: u32, f: Option<u8>, i: usize) {
        let id = WRITTEN + i as u64;
        match f {
            Some(f) => self.map.get_mut(&key_of(j)).unwrap()[f as usize] = id,
            None => assert!(self.map.insert(key_of(j), [id; 10]).is_none()),
        }
    }
}
/// All rows and values of a list, for the checks with several threads and after a run.
pub struct Truth {
    n: usize,
    /// Every key that is loaded or inserted, in order, with the number of its row.
    pub order: Vec<(Key, u32)>,
    /// The operation that inserts row `n + z`.
    inserts: Vec<u32>,
    /// Row, field and operation of every update, by row and then in the order of the list.
    updates: Vec<(u32, u8, u32)>,
    /// Rows to which a write has returned: an inserted one must be there, a loaded one has changed.
    wrote: Vec<AtomicBool>,
}
impl Truth {
    pub fn new(d: &Data, l: &List) -> Truth {
        let (mut inserts, mut updates) = (vec![], vec![]);
        for (i, &o) in l.ops.iter().enumerate() {
            let o = Op(o);
            match o.kind() {
                Insert => {
                    assert!(o.key() as usize == d.n + inserts.len());
                    inserts.push(i as u32)
                }
                Update | Rmw => updates.push((o.key(), o.field(), i as u32)),
                _ => {}
            }
        }
        updates.sort_by_key(|x| x.0); // Stable: those of one row stay in their order.
        let all = d.n + inserts.len();
        let mut order: Vec<_> = (0..all as u32).map(|j| (key_of(j), j)).collect();
        order.sort_unstable();
        Truth {
            n: d.n,
            order,
            inserts,
            updates,
            wrote: (0..all).map(|_| false.into()).collect(),
        }
    }
    /// The first value of a row, and its updates.
    pub fn of(&self, j: u32) -> (u64, &[(u32, u8, u32)]) {
        let first = if (j as usize) < self.n {
            j as u64
        } else {
            WRITTEN + self.inserts[j as usize - self.n] as u64
        };
        let a = self.updates.partition_point(|x| x.0 < j);
        (
            first,
            &self.updates[a..a + self.updates[a..].partition_point(|x| x.0 == j)],
        )
    }
    /// The row after all operations, one after the other.
    pub fn last(&self, j: u32, k: &[u8], v: &[u8]) {
        let (first, up) = self.of(j);
        let mut want = [first; 10];
        up.iter()
            .for_each(|x| want[x.1 as usize] = WRITTEN + x.2 as u64);
        exact(v, &want, k);
    }
    /// With several threads: each field has a value that the list gives to it. Two updates of a row at the same
    /// time can lose one of them, as in YCSB, for an update is a read and a write; but the last write to a row
    /// holds its own field, so once a write has returned (`changed`) the row is not the first one any more.
    pub fn some(&self, j: u32, k: &[u8], v: &[u8], changed: bool) {
        let (first, up) = self.of(j);
        let (mut n, mut new) = (0, false);
        fields(v, |f, at| {
            let old = is(v, at.clone(), first, f);
            let ok = old
                || up
                    .iter()
                    .any(|x| x.1 == f && is(v, at.clone(), WRITTEN + x.2 as u64, f));
            assert!(
                n < 10 && f == ORDER[n] && ok,
                "no valid version of key {}, field {f}",
                text(k)
            );
            new |= !old;
            n += 1;
        });
        assert!(
            n == 10 && (new || !changed),
            "no valid version of key {}: {n} fields, or older than a write that had returned",
            text(k)
        );
    }
}
/// Several threads: each row is a version of its key, not older than the first write that had returned
/// before the read began; ranges are in order and miss no row that was there when they began.
pub struct Valid<'a> {
    t: &'a Truth,
    /// Places in `order`: where the read starts, and the next one that may come.
    from: usize,
    next: usize,
    /// For each place from `from` on: whether a write to the row had returned when the read began.
    before: Vec<bool>,
    left: usize,
    rows: u64,
}
impl<'a> Valid<'a> {
    pub fn new(t: &'a Truth) -> Self {
        Valid {
            t,
            from: 0,
            next: 0,
            before: vec![],
            left: 0,
            rows: 0,
        }
    }
    /// None of the rows at `self.next..to` was there when the read began.
    fn none(&self, to: usize) {
        for p in self.next..to {
            assert!(
                self.t.order[p].1 as usize >= self.t.n && !self.before[p - self.from],
                "key {} is missing",
                text(&self.t.order[p].0)
            );
        }
    }
}
impl Eye for Valid<'_> {
    fn start(&mut self, k: &Key, limit: usize, one: bool) {
        self.from = self.t.order.partition_point(|x| x.0 < *k);
        (self.next, self.left) = (self.from, limit);
        self.before.clear();
        // As far as the read can go: until `limit` rows that were there.
        let mut there = 0;
        for x in &self.t.order[self.from..] {
            let w = self.t.wrote[x.1 as usize].load(SeqCst);
            self.before.push(w);
            there += (w || (x.1 as usize) < self.t.n) as usize;
            if there == limit || one {
                break;
            }
        }
    }
    fn row(&mut self, k: &[u8], v: &[u8]) {
        let end = self.from + self.before.len();
        let p = (self.next..end).find(|&p| &*self.t.order[p].0 == k);
        let p = p.unwrap_or_else(|| panic!("key {} out of order", text(k)));
        assert!(self.left > 0, "a row too many");
        self.none(p);
        let j = self.t.order[p].1;
        self.t.some(
            j,
            k,
            v,
            (j as usize) < self.t.n && self.before[p - self.from],
        );
        self.next = p + 1;
        self.left -= 1;
        self.rows += 1;
    }
    fn end(&mut self) {
        if self.left > 0 {
            self.none(self.from + self.before.len());
        }
    }
    fn seen(&self) -> (u64, u64) {
        (self.rows, 0)
    }
    fn wrote(&mut self, j: u32, _: Option<u8>, _: usize) {
        self.t.wrote[j as usize].store(true, SeqCst);
    }
}
