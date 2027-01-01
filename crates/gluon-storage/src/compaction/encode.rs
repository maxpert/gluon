//! How the writers of a merge or a flush pack values: the settings, the size a
//! dictionary is judged by, and what the parts of a split merge share.

use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::budget::Waits;
use crate::compress::{self, EncodePool};

/// How a table writer encodes, if its codec is simdlz.
#[derive(Debug, Clone)]
pub(crate) struct Encode {
    /// `WriteMode::Dictionaries`: a prefix and a per-table dictionary;
    /// otherwise (`NoDictionary`) every table is slot 0.
    pub dictionaries: bool,
    /// `compression.min_value_bytes`.
    pub min_value_bytes: usize,
    /// The stored bytes a compaction cuts its tables at, for [`expected_candidates`].
    /// 0 for a flush, which knows how much it has to write.
    pub target_stored: u64,
    /// The store's encode workers; `None`: encode on the job's thread.
    pub pool: Option<Arc<EncodePool>>,
}

/// The raw bytes of candidates (values that a dictionary could pack) in a whole table,
/// from its buffered first entries: they have `cand` such bytes and take `stored` bytes
/// ([`stored_estimate`]). `cand` if the table `ended` inside the buffer; else scaled to
/// `target`, the stored bytes of a whole table, and never below `cand`.
pub(super) fn expected_candidates(cand: u64, stored: u64, target: u64, ended: bool) -> u64 {
    if ended || stored == 0 || target <= stored {
        return cand;
    }
    let t = u128::from(cand) * u128::from(target) / u128::from(stored);
    u64::try_from(t).unwrap_or(u64::MAX).max(cand)
}

/// The buffered entries' stored size, `16 + key + value` each with
/// a candidate's value stored without a dictionary: their raw size `raw` with
/// the candidates' `cand` bytes scaled by the held-out candidates'
/// stored-without-a-dictionary ratio (`score`). An estimate, so that the buffer
/// is not encoded a second time.
pub(super) fn stored_estimate(raw: u64, cand: u64, score: &compress::KeepScore) -> u64 {
    if score.held_out_raw == 0 {
        return raw;
    }
    let scaled =
        u128::from(cand) * u128::from(score.stored_without) / u128::from(score.held_out_raw);
    let scaled = u64::try_from(scaled).unwrap_or(u64::MAX);
    raw.saturating_sub(cand).saturating_add(scaled)
}

/// What the packers of a split merge's parts share, so that together they hold
/// little more than one does.
#[derive(Debug)]
pub(crate) struct Shared {
    /// How many parts share this.
    parts: usize,
    /// What a part waits for the turn for.
    waits: Waits,
    /// Whether a part has the turn.
    taken: Mutex<bool>,
    left: Condvar,
    #[cfg(test)]
    trainers: Option<Arc<Trainers>>,
}

#[cfg(test)]
thread_local! {
    /// The turns that this thread took.
    pub(crate) static TURNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Counts the parts that train, of the merges that this thread starts.
    pub(crate) static TRAINERS: std::cell::RefCell<Option<Arc<Trainers>>> =
        const { std::cell::RefCell::new(None) };
}

/// How many parts of a merge train a dictionary at the same time. The first to come
/// wait until `want` are there. Or the first one fails, once another waits for its turn.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct Trainers {
    want: usize,
    fails: bool,
    now: Mutex<Counts>,
    more: Condvar,
}

#[cfg(test)]
#[derive(Debug, Default)]
struct Counts {
    /// Parts that train now, and the most there were.
    now: usize,
    most: usize,
    /// Parts that came for the turn while another had it.
    waited: usize,
}

#[cfg(test)]
impl Trainers {
    pub(crate) fn new(want: usize) -> Arc<Trainers> {
        Arc::new(Trainers {
            want,
            fails: false,
            now: Mutex::default(),
            more: Condvar::new(),
        })
    }

    /// The part that trains first fails, once another waits for the turn.
    pub(crate) fn that_fail() -> Arc<Trainers> {
        Arc::new(Trainers {
            want: 1,
            fails: true,
            now: Mutex::default(),
            more: Condvar::new(),
        })
    }

    pub(crate) fn most(&self) -> usize {
        self.now.lock().unwrap().most
    }

    pub(crate) fn waited(&self) -> usize {
        self.now.lock().unwrap().waited
    }
}

/// A part that trains, until it drops.
#[cfg(test)]
pub(super) struct Trains(Arc<Trainers>);

#[cfg(test)]
impl Drop for Trains {
    fn drop(&mut self) {
        self.0.now.lock().unwrap().now -= 1;
    }
}

/// The turn to hold the most ([`Shared::turn`]), until it drops.
#[derive(Debug)]
pub(super) struct Turn(Arc<Shared>);

impl Drop for Turn {
    fn drop(&mut self) {
        *self.0.taken.lock().unwrap_or_else(PoisonError::into_inner) = false;
        self.0.left.notify_one();
    }
}

impl Shared {
    /// `waits`: by the room that was counted for the parts.
    pub(crate) fn new(parts: usize, waits: Waits) -> Arc<Shared> {
        Arc::new(Shared {
            parts: parts.max(1),
            waits,
            taken: Mutex::new(false),
            left: Condvar::new(),
            #[cfg(test)]
            trainers: TRAINERS.with_borrow(Clone::clone),
        })
    }

    /// Waits until no other part has the turn, and takes it. An output has it for what [`Shared::waits`] says: while its dictionary is trained and its first rows
    /// are handed on, and from the key after [`Waits::free_keys`] to its end.
    ///
    /// No part waits for ever. The one that has the turn waits only for encode threads,
    /// which wait for no part, for its reads and writes, and for the lock of the table
    /// cache. A part that waits here holds no lock, no read in progress and no table that
    /// it is loading; its lots are finished without it. The turn goes back when the output
    /// ends, and by its drop after an error, a stop or a panic. The order of the parts
    /// changes no byte.
    pub(super) fn turn(self: &Arc<Shared>) -> Turn {
        let taken = self.taken.lock().unwrap_or_else(PoisonError::into_inner);
        #[cfg(test)]
        if *taken && let Some(t) = &self.trainers {
            t.now.lock().unwrap().waited += 1;
            t.more.notify_all();
        }
        let taken = self.left.wait_while(taken, |t| *t);
        *taken.unwrap_or_else(PoisonError::into_inner) = true;
        #[cfg(test)]
        TURNS.set(TURNS.get() + 1);
        Turn(Arc::clone(self))
    }

    /// What an output waits for the turn for.
    pub(super) fn waits(&self) -> Waits {
        self.waits
    }

    /// A part trains until this drops.
    #[cfg(test)]
    pub(super) fn trains(&self) -> crate::error::Result<Option<Trains>> {
        let Some(t) = &self.trainers else {
            return Ok(None);
        };
        let mut now = t.now.lock().unwrap();
        now.now += 1;
        now.most = now.most.max(now.now);
        t.more.notify_all();
        let long = std::time::Duration::from_secs(30);
        let short = |n: &mut Counts| n.most < t.want || t.fails && n.waited == 0;
        drop(t.more.wait_timeout_while(now, long, short));
        let trains = Trains(Arc::clone(t));
        if t.fails {
            return Err(std::io::Error::other("a part fails").into());
        }
        Ok(Some(trains))
    }

    /// The parts of the merge.
    pub(super) fn parts(&self) -> usize {
        self.parts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stored estimate scales the candidates by the held-out
    /// ratio and keeps the rest raw.
    #[test]
    fn the_stored_estimate_scales_only_the_candidates() {
        let score = compress::KeepScore {
            held_out_raw: 1_000,
            stored_without: 250,
            stored_with: 100,
        };
        assert_eq!(stored_estimate(10_000, 8_000, &score), 2_000 + 2_000);
        let none = compress::KeepScore::default();
        assert_eq!(stored_estimate(10_000, 8_000, &none), 10_000);
    }

    /// One part has the turn at a time, and the next gets it when that one gives it back.
    #[test]
    fn one_part_has_the_turn() {
        let shared = Shared::new(2, Waits::Hashes(10));
        let first = shared.turn();
        assert!(*shared.taken.lock().unwrap());
        std::thread::scope(|s| {
            let next = s.spawn(|| {
                let turn = shared.turn();
                // Only now: the first gave it back before it was left.
                assert!(*shared.taken.lock().unwrap());
                drop(turn);
            });
            assert!(!next.is_finished());
            drop(first);
            next.join().unwrap();
        });
        assert!(!*shared.taken.lock().unwrap());
    }

    #[test]
    fn expected_candidates_scale_up_only() {
        // 3 MB of 4 MB raw, stored in 2 MB, of a table of 64 MB.
        let t = expected_candidates(3_000_000, 2_000_000, 64_000_000, false);
        assert_eq!(t, 96_000_000);
        assert_eq!(expected_candidates(100, 1_000, 10_000, false), 1_000);
        assert_eq!(expected_candidates(100, 1_000, 10_000, true), 100);
        assert_eq!(expected_candidates(100, 1_000, 500, false), 100);
        assert_eq!(expected_candidates(100, 0, 500, false), 100);
        assert_eq!(expected_candidates(u64::MAX, 1, u64::MAX, false), u64::MAX);
    }
}
