//! Tables of frames in a store, where a test needs the store's insides: tables
//! held as shells, and what a flush charges.

use super::*;
use crate::fs::SimFs;

fn opts(cache: u64) -> Options {
    Options {
        block_cache_bytes: cache,
        entry_cache_share: 0,
        reserve_bytes: Some(0),
        adaptive_io: false,
        background: Background::Manual,
        ..Options::default()
    }
}

fn open(fs: &SimFs, o: Options) -> Db {
    Db::open(Arc::new(fs.clone()), Path::new("/db"), o).unwrap()
}

fn key(i: u32) -> Vec<u8> {
    format!("k{i:07}").into_bytes()
}

fn value(i: u32) -> Vec<u8> {
    let len = match i % 50 {
        0 => 9_000,
        1 => 70_000,
        _ => 40,
    };
    let mut rng = crate::fs::SimRng::new(u64::from(i));
    let mut v = vec![b'v'; len];
    v[..len / 2].fill_with(|| rng.below(256) as u8);
    v
}

/// A store whose one table lies in level 1, since a table of level 0 is never
/// held as a shell. The room for metadata is a little more than the table takes,
/// so that it is not pinned; `promotes`: and enough for a shell to become a full
/// table again.
fn level_1(cache: u64, n: u32, promotes: bool) -> Db {
    let fs = SimFs::new();
    let db = open(&fs, opts(cache));
    for i in 0..n {
        db.put(&key(2 * i), &value(i)).unwrap();
    }
    db.flush().unwrap();
    let meta = db.core.current().version.levels[0][0].meta.clone();
    let mut edit = VersionEdit::new();
    edit.remove_table(0, meta.number).add_table(1, meta);
    db.core
        .state()
        .manifest_mut()
        .unwrap()
        .append(&edit)
        .unwrap();
    db.close().unwrap();
    let mut o = opts(cache);
    let db = open(&fs, o.clone());
    // With the buffers of a read, as large as these values make them.
    for i in 0..if promotes { n } else { 1 } {
        db.get(&key(2 * i)).unwrap();
    }
    // A promotion leaves a 16th of the limit free, a load does not.
    let live = db.memory_usage().metadata.live;
    o.metadata_limit = Some(if promotes {
        live * 10 / 9
    } else {
        live * 20 / 19
    });
    db.close().unwrap();
    let db = open(&fs, o);
    assert_eq!(db.shape().tables, [0, 1]);
    db
}

/// The reads of `f`.
fn reads(db: &Db, f: impl FnOnce()) -> u64 {
    let ops = || {
        let s = db.io_stats();
        s.fg.ops + s.ungated.ops
    };
    let before = ops();
    f();
    ops() - before
}

#[test]
fn frame_get_shell() {
    let n = 20_000;
    for cache in [0, 8 << 20] {
        let db = level_1(cache, n, false);
        let number = db.core.current().version.levels[1][0].meta.number;
        let full = reads(&db, || {
            db.get(&key(2 * 777)).unwrap();
        });
        assert_eq!(full, 1);
        let held = db.memory_usage().metadata.live;
        assert!(db.demote_table(number).unwrap());
        assert_eq!(db.table_cache_stats().shells, 1);
        assert!(db.memory_usage().metadata.live < held);

        // Any promotion would count its reads.
        let mut most = 0;
        for i in (0..n).step_by(331) {
            let got = |k: u32| db.get(&key(k)).unwrap();
            most = most.max(reads(&db, || assert!(got(2 * i) == Some(value(i)))));
            assert_eq!(got(2 * i + 1), None);
            let mut part = Vec::new();
            let len = db.get_part(&key(2 * i), 10, 20, &mut part).unwrap();
            assert_eq!(len, Some(value(i).len()));
            assert!(part == value(i)[10..30]);
        }
        println!("cache {cache}: at most {most} reads for a get on a shell");
        // The filter page, the index page below the root, the frame and, with
        // no note, the end value behind it.
        assert!((2..=4).contains(&most), "{most}");
        assert_eq!(db.get(&key(2 * n + 1)).unwrap(), None);
        let keys: Vec<_> = (300..500).map(key).collect();
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        for (i, v) in (300u32..500).zip(db.multi_get(&refs).unwrap()) {
            assert!(v == (i % 2 == 0).then(|| value(i / 2)), "{i}");
        }
        if cache > 0 {
            // All of it cached: no read, as a full table. But only the frame says
            // where an end value lies, and one of 70,000 bytes is not kept.
            for (k, n) in [(304, 0), (306, 0), (300, 1), (302, 2)] {
                let again = reads(&db, || {
                    db.get(&key(k)).unwrap();
                });
                assert_eq!(again, n, "{k}");
            }
        }
        assert_eq!(db.table_cache_stats().promotions, 0);
    }
}

#[test]
fn a_shell_becomes_a_full_table_again() {
    let n = 20_000;
    let db = level_1(0, n, true);
    let number = db.core.current().version.levels[1][0].meta.number;
    db.get(&key(0)).unwrap();
    assert!(db.demote_table(number).unwrap());
    // Reads of a shell promote it where there is room.
    for i in (0..n).step_by(97) {
        assert!(db.get(&key(2 * i)).unwrap() == Some(value(i)));
        assert_eq!(db.get(&key(2 * i + 1)).unwrap(), None);
    }
    db.promote_table(number).unwrap();
    let s = db.table_cache_stats();
    assert_eq!((s.shells, s.promotions, s.promote_failures), (0, 1, 0));
    let full = reads(&db, || {
        db.get(&key(2 * 777)).unwrap();
    });
    assert_eq!(full, 1);
}

/// What a flush says it holds stays within the reserve made for one, and leaves
/// free what no builder charges: the file's write buffer, the flush's cursor and
/// the encoders of the pool.
#[test]
fn a_flush_stays_within_its_reserve() {
    use crate::compress::{CompressionOptions, ENCODER_CONTEXT_BYTES, WriteMode};
    const MEMTABLE: usize = 40 << 20;
    let mut over = Vec::new();
    // A block cache of 12 MiB leaves no room for dictionaries. With them the most
    // is held while one is trained, before the table is built.
    for (mode, cache) in [
        (WriteMode::Off, 0),
        (WriteMode::NoDictionary, 12 << 20),
        (WriteMode::Dictionaries, 0),
    ] {
        let on = mode != WriteMode::Off;
        // Small values: many keys. 2,100 bytes: two do not fit a page, so there are
        // the most frames. Long ones: just above half of what a buffer that doubles
        // takes, and the most that is held packed. 0: 255 small values under keys of
        // 1 KiB before each of the longest.
        for len in [30, 300, 2_100, 5_000, 600_000, 1 << 20, (1 << 20) + 1, 0] {
            let fs = SimFs::new();
            let mut o = opts(cache);
            if !on {
                o.compression = CompressionOptions::off();
            }
            let db = open(&fs, o);
            assert_eq!(db.core.write_mode, mode, "fixture");
            let row = |i: u32| match len {
                0 => {
                    let mut k = vec![b'k'; 1000];
                    k.extend_from_slice(&key(i));
                    (k, if i % 256 == 255 { 1 << 20 } else { 1 })
                }
                _ => (key(i), len),
            };
            let mut i = 0;
            while db.core.current().mem.approximate_bytes() < MEMTABLE {
                let (k, len) = row(i);
                let mut v = value(i % 50 * 50 + 1);
                v.resize(len, b'x');
                db.put(&k, &v).unwrap();
                i += 1;
            }
            let before = db.memory_usage().metadata.live;
            budget::take_metadata_peak();
            db.flush().unwrap();
            let peak = db.core.ledger.background_peak();
            // The index entries of all frames are there before the table is open.
            let kept = budget::take_metadata_peak() - before;
            let v = db.core.current();
            let frames = {
                let t = v.version.levels[0][0].table().unwrap();
                u64::from(t.table().footer().frames)
            };
            assert!(kept > frames * 26, "{kept} for {frames} frames");
            drop(v);
            let mut room = budget::reserve_terms_in(&db.core.opts, mode).0 - (3 << 19);
            if on {
                room -= u64::from(db.core.opts.compression.threads) * ENCODER_CONTEXT_BYTES;
            }
            println!("{mode:?}, values of {len}: {peak} of {room}");
            if peak > room {
                over.push((mode, len, peak, room));
            }
            assert_eq!(db.memory_usage().background.live, 0);
            assert!(db.get(&row(i / 2).0).unwrap().is_some());
        }
    }
    assert!(over.is_empty(), "(mode, length, peak, room): {over:?}");
}

/// The reserve of a flush does not depend on the memtable.
#[test]
fn the_reserve_of_a_flush_does_not_grow_with_the_memtable() {
    use crate::compress::{CompressionOptions, WriteMode};
    for mode in [
        WriteMode::Off,
        WriteMode::NoDictionary,
        WriteMode::Dictionaries,
    ] {
        let reserve = [40 << 20, 64 << 20, 1 << 30].map(|memtable_bytes| {
            let mut o = opts(0);
            o.memtable_bytes = memtable_bytes;
            if mode == WriteMode::Off {
                o.compression = CompressionOptions::off();
            }
            budget::reserve_terms_in(&o, mode).0
        });
        assert_eq!(reserve, [reserve[0]; 3], "{mode:?}");
    }
}

/// The index entries, the note and the filter of a flush are charged to the metadata
/// share while it runs. They are let go when it fails, and at its end the open table
/// is charged in their place.
#[test]
fn a_flush_charges_its_index_to_the_metadata_share() {
    use crate::fs::SimOp;
    use std::sync::atomic::AtomicU32;
    // The index entries and the filter of the table, from the flush that ends.
    let (mut index, mut filter, mut frames) = (0, 0, 0);
    for fail in [None, Some((SimOp::Append, 40)), Some((SimOp::Sync, 0))] {
        let fs = SimFs::new();
        let db = open(&fs, opts(12 << 20));
        // Two of these values do not fit a page: the most frames.
        for i in 0..5_000 {
            let mut v = value(i % 50 * 50 + 1);
            v.resize(2_100, b'x');
            db.put(&key(i), &v).unwrap();
        }
        let before = db.memory_usage().metadata.live;
        budget::take_metadata_peak();
        if let Some((op, after)) = fail {
            let seen = AtomicU32::new(0);
            let table = move |p: &Path| {
                p.to_string_lossy().contains("build-")
                    && seen.fetch_add(1, Ordering::Relaxed) == after
            };
            fs.fail_next(op, table, std::io::ErrorKind::Other, 1);
        }
        let got = db.flush();
        assert_eq!(got.is_err(), fail.is_some(), "{fail:?}");
        assert_eq!(fs.faults_fired(), u64::from(fail.is_some()));
        let peak = budget::take_metadata_peak() - before;
        let live = db.memory_usage();
        assert_eq!(live.background.live, 0, "{fail:?}");
        println!("{fail:?}: {peak} at most, index {index}, filter {filter}");
        match fail {
            None => {
                let v = db.core.current();
                let t = v.version.levels[0][0].table().unwrap();
                let f = t.table().footer();
                frames = u64::from(f.frames);
                assert!(frames > 2_000);
                // A place in a list of keys, a sequence number, a page and the rest.
                index = frames * (8 + 8 + 4 + 6 + key(0).len() as u64);
                filter = u64::from(f.filter_pages_per_plane) * 4_096;
                assert_eq!(live.metadata.live - before, t.charged() + t.dict_charged());
            }
            // All frames are written: what is charged is what is held. Lists have up
            // to an eighth to spare, and the note has at most 10 bytes a frame.
            Some((SimOp::Sync, _)) => {
                let most = (index + 10 * frames) * 9 / 8 + 1_024 + filter;
                assert!((index + filter..=most).contains(&peak), "{peak}, {most}");
                assert_eq!(live.metadata.live, before);
            }
            Some(_) => {
                assert!(peak > 0 && peak < index, "{peak} of {index}");
                assert_eq!(live.metadata.live, before);
            }
        }
    }
}

/// Scans and iterators over a shell: its index is read page by page, both ways.
#[test]
fn frame_iter_shell() {
    let n = 20_000;
    for cache in [0, 8 << 20] {
        let db = level_1(cache, n, false);
        let number = db.core.current().version.levels[1][0].meta.number;
        // An iterator's own charge can push the shell out of the table cache;
        // the iterator holds it and goes on. The next one needs a new shell.
        let shell = || {
            db.get(&key(0)).unwrap();
            db.demote_table(number).unwrap();
            let s = db.table_cache_stats();
            assert_eq!((s.shells, s.promotions), (1, 0));
        };
        let mut rows = RangeBuf::new();
        for (lo, len) in [(0, 40), (7_777, 1), (9_000, 700), (n - 10, 100)] {
            let hi = (lo + len).min(n);
            let (a, z) = (key(2 * lo), key(2 * hi));
            shell();
            db.scan_into(&a, Some(&z), usize::MAX, &mut rows).unwrap();
            assert_eq!(rows.len() as u32, hi - lo);
            for (i, (k, v)) in (lo..hi).zip(rows.iter()) {
                assert!(k == key(2 * i) && v == value(i), "{i}");
            }
            let opts = IterOptions::default().lower_bound(&a).upper_bound(&z);
            shell();
            let mut it = db.iter(opts).unwrap();
            it.seek_to_last().unwrap();
            for i in (lo..hi).rev() {
                assert_eq!(it.key(), Some(&key(2 * i)[..]));
                if i % 50 < 3 {
                    assert!(it.value().unwrap() == value(i));
                }
                it.prev().unwrap();
            }
            assert!(!it.valid());
        }
        shell();
        // All keys, over every page of the index, there and back.
        let mut it = db.iter(IterOptions::default().keys_only()).unwrap();
        it.seek_to_first().unwrap();
        for i in 0..n {
            assert_eq!(it.key(), Some(&key(2 * i)[..]));
            it.next().unwrap();
        }
        assert!(!it.valid());
        it.seek_to_last().unwrap();
        for i in (0..n).rev() {
            assert_eq!(it.key(), Some(&key(2 * i)[..]));
            it.prev().unwrap();
        }
        assert!(!it.valid());
        // Turns, some at the edges of frames and of pages of the index.
        for at in (30..n).step_by(617) {
            shell();
            let mut it = db.iter(IterOptions::default().keys_only()).unwrap();
            it.seek(&key(2 * at - 1)).unwrap();
            for back in [true, true, false, false, true] {
                it.key().unwrap();
                if back { it.prev() } else { it.next() }.unwrap();
            }
            assert_eq!(it.key(), Some(&key(2 * at - 2)[..]));
        }
    }
}

/// Writes other bytes over the first value block of the table `b`, and seals its
/// frame again. The rows of the frame, and the first of its second block.
fn break_first_block(b: &mut [u8], seed: u64) -> (u32, u32) {
    use crate::compress::TableDict;
    use crate::frame::{header, key_block::KeyBlock};
    let k = gluon_simd::kernels();
    let page: &mut crate::page::PageBuf = b.first_chunk_mut().unwrap();
    let mut keys = Vec::new();
    let none = TableDict::none();
    let head = header::open(page, 0, seed, &none, k, &mut keys).unwrap();
    let kb = KeyBlock::parse(&keys, &head).unwrap();
    let first = kb.block_of(0);
    assert!(first.stored < first.raw && kb.blocks() > 1);
    page[first.at..first.at + first.stored].fill(0xFF);
    header::seal(page, 0, seed, k).unwrap();
    (kb.rows() as u32, first.rows.end as u32)
}

/// A value block that does not unpack, in a frame whose checksum is right: its rows
/// are an error, with a cache and without, and the rows of the other blocks are
/// served.
#[test]
fn a_block_that_does_not_unpack() {
    for cache in [0, 8 << 20] {
        let fs = SimFs::new();
        let db = open(&fs, opts(cache));
        let text = |i: u32| {
            let i = i.wrapping_mul(0x9E37_79B9) >> 8;
            format!("{{\"user\":{i},\"state\":\"active\"}},").repeat(10)
        };
        for i in 0..2_000 {
            db.put(&key(i), text(i).as_bytes()).unwrap();
        }
        db.flush().unwrap();
        let meta = db.core.current().version.levels[0][0].meta.clone();
        db.close().unwrap();

        let path = table_path(Path::new("/db"), meta.number);
        let file = fs.open(&path).unwrap();
        let mut b = vec![0; file.len() as usize];
        file.read_exact_at(0, &mut b).unwrap();
        // The bytes of the first frame's first block become others, sealed again.
        // `rows`: those of the frame; `second`: the first row of its second block.
        let seed = table_cache::identity(&meta).seed();
        let (rows, second) = break_first_block(&mut b, seed);
        fs.remove(&path).unwrap();
        let mut w = fs.create(&path).unwrap();
        w.append(&b).unwrap();
        w.sync().unwrap();
        drop(w);
        fs.sync_dir(Path::new("/db")).unwrap();

        let db = open(&fs, opts(cache));
        for _ in 0..2 {
            for i in 0..rows + 5 {
                match db.get(&key(i)) {
                    Err(Error::Corruption(_)) => assert!(i < second, "cache {cache}, row {i}"),
                    got => {
                        assert!(i >= second, "cache {cache}, row {i}");
                        assert!(got.unwrap().as_deref() == Some(text(i).as_bytes()));
                    }
                }
            }
        }
        let mut it = db.iter(crate::IterOptions::default()).unwrap();
        it.seek(&key(second)).unwrap();
        assert!(it.value() == Some(text(second).as_bytes()));
    }
}

/// What an iterator over a table of `n` rows holds after a seek: over the full table, and
/// over its shell.
fn held_by_a_source(n: u32) -> (usize, usize) {
    use crate::table::{How, TableIter};
    use crate::table_base::scan::ReadAhead;
    let db = level_1(0, n, false);
    let version = Arc::clone(&db.core.current().version);
    let h = &version.levels[1][0];
    let held = || {
        let how = How {
            keys_only: false,
            limit: None,
            lower: None,
            upper: None,
            widest: 0,
            pace: None,
        };
        let mut it = TableIter::new(h.table().unwrap(), None, how, ReadAhead::default());
        it.seek(&key(2 * 77)).unwrap();
        it.held_bytes()
    };
    let full = held();
    assert!(db.demote_table(h.meta.number).unwrap());
    let shell = held();
    assert_eq!(db.table_cache_stats().shells, 1);
    (full, shell)
}

/// Over a shell an iterator holds a page of the index too, and counts it.
#[test]
fn a_source_over_a_shell_counts_its_index_page() {
    let (full, shell) = held_by_a_source(20_000);
    // The places of its frames are less than a page.
    assert!(shell > full + crate::page::PAGE_SIZE, "{shell} and {full}");
}

/// The index of a small table is its root alone, which the shell holds and is charged for:
/// an iterator adds the places of the frames, but not that page again.
#[test]
fn a_source_over_a_shell_does_not_count_the_root() {
    let (full, shell) = held_by_a_source(500);
    assert!(shell > full, "fixture: {shell} and {full}");
    assert!(shell < full + crate::page::PAGE_SIZE, "{shell} and {full}");
}

/// An iterator over a table counts the blocks of the cache that it holds, also if the cache
/// does not keep them, and lets them go: those that a range passed, and all at its end.
#[test]
fn a_source_counts_the_blocks_it_holds() {
    use crate::iter::{Gone, Range};
    use crate::table::{How, TableIter};
    use crate::table_base::scan::ReadAhead;
    // At least the values of a block of these rows.
    const BLOCK: usize = 3_000;
    for cache in [1, 8 << 20] {
        let db = open(&SimFs::new(), opts(cache));
        for i in 0..2_000u32 {
            db.put(&key(i), &[i as u8; 300]).unwrap();
        }
        db.flush().unwrap();
        db.scan(b"", None, usize::MAX).unwrap();
        let table = db.core.current().version.levels[0][0].table().unwrap();
        let how = How {
            keys_only: false,
            limit: Some(2_000),
            lower: None,
            upper: None,
            widest: 0,
            pace: None,
        };
        let pages = db.core.cache.as_deref();
        let mut it = TableIter::new(table, pages, how, ReadAhead::default());
        it.seek(b"").unwrap();
        for _ in 0..100 {
            assert!(it.next().unwrap());
        }
        if cache > 1 {
            // It asked for the entries that come next, and then goes past them.
            let before = it.held_bytes();
            let mut range = Range {
                snapshot: MAX_SEQ,
                end: None,
                limit: 1_000,
                span: None,
            };
            let mut gone = Gone {
                key: Vec::new(),
                on: false,
            };
            let mut rows = PinnedRows::new();
            assert!(it.rest(&mut range, &mut gone, &mut rows).unwrap());
            assert_eq!(rows.len(), 1_000);
            let after = it.held_bytes();
            assert!(after + 2 * BLOCK < before, "{after} after {before}");
        }
        loop {
            let held = it.held_bytes();
            if !it.next().unwrap() {
                let after = it.held_bytes();
                // The last block may have a row alone.
                assert!(after + 300 <= held, "cache {cache}: {after} after {held}");
                break;
            }
        }
    }
}
