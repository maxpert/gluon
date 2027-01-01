//! What a frame is checked for when it is read again. The checksum is computed
//! at every read; the rules behind it once for the same bytes.

mod frame_util;

use frame_util::*;
use gluon_storage::compress::Codec;
use gluon_storage::error::{Error, Result};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table::{Got, Reader, Table, TableBuilder};
use gluon_storage::table_base::counters::{FrameChecks, frame_checks};
use gluon_storage::table_base::sink::MemSink;

/// Reads the newest version of `r`; also the checks it made, full and by
/// checksum alone.
fn read(t: &Table, r: &Row) -> (Result<bool>, u64, u64) {
    let (mut reader, mut out) = (Reader::default(), Vec::new());
    let FrameChecks { full, identity } = frame_checks();
    let got = t.get(&r.key, MAX_SEQ, &mut reader, &mut out);
    let after = frame_checks();
    let right = got.map(|g| matches!(g, Got::Value { .. }) && Some(&out) == r.value.as_ref());
    (right, after.full - full, after.identity - identity)
}

fn rows() -> Vec<Row> {
    let key = |i: u64| format!("key{i:05}");
    (0..400)
        .map(|i| row(key(i), 1_000 + i, text(i, 200)))
        .collect()
}

#[test]
fn the_same_bytes_pass_every_rule_once() {
    let rows = rows();
    let b = build(&rows, Codec::Simdlz, None);
    assert!(frames(&b).len() > 2);
    let (t, mem) = open(&b);
    let (mut full, mut again) = (0, 0);
    let frames = frames_of(&b, &rows);
    // The note leads to an end value without its frame.
    let ends = frames.iter().filter(|f| f.value.is_some());
    let ends: Vec<_> = ends.map(|f| &f.rows.last().unwrap().key).collect();
    for r in &rows {
        let (right, f, i) = read(&t, r);
        assert!(right.unwrap());
        assert_eq!(f + i, u64::from(!ends.contains(&&r.key)));
        (full, again) = (full + f, again + i);
    }
    assert_eq!(mem.reads().len(), rows.len());
    assert_eq!(full as usize, frames.len());
    assert_eq!(again as usize, rows.len() - ends.len() - frames.len());
}

#[test]
fn other_bytes_after_a_good_read_are_refused() {
    let rows = rows();
    let b = build(&rows, Codec::Simdlz, None);
    let (t, mem) = open(&b);
    let at = frames(&b)[0];
    for r in &rows[..2] {
        assert!(read(&t, r).0.unwrap());
    }
    let refused = |what: &str, checks: (u64, u64)| {
        let (got, full, again) = read(&t, &rows[0]);
        assert!(matches!(got, Err(Error::Corruption(_))), "{what}: {got:?}");
        assert_eq!((full, again), checks, "{what}");
    };

    // Any byte under the old checksum.
    for byte in (0..PAGE).step_by(97).chain(4_064..PAGE) {
        let mut p = b.pages[at];
        p[byte] ^= 0x10;
        mem.put(at * PAGE, &p);
        refused(&format!("byte {byte}"), (0, 0));
    }
    // A dictionary that the table does not have, under a right checksum, meets the
    // rules again. The table's first frame starts at its first byte.
    assert_eq!(at, 0);
    let mut p = b.pages[at];
    p[12] = 1;
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&p[8..], ID.seed());
    p[..8].copy_from_slice(&sum.to_le_bytes());
    mem.put(at * PAGE, &p);
    refused("a wrong slot", (1, 0));
    refused("a wrong slot again", (1, 0));
    // Another good frame of the table in its place: the checksum knows the place.
    mem.put(at * PAGE, &b.pages[frames(&b)[1]]);
    refused("another frame", (0, 0));
    // The frame of another table that has the same rows at the same place.
    let id = gluon_storage::page::ObjectIdentity {
        object_id: ID.object_id + 1,
        ..ID
    };
    let mut other = TableBuilder::new(MemSink::default(), options(Codec::Simdlz), id, None);
    fill(&mut other, &rows);
    let (other, _) = other.finish().unwrap();
    assert_ne!(other.pages[at], b.pages[at]);
    assert_eq!(other.pages[at][8..], b.pages[at][8..]);
    mem.put(at * PAGE, &other.pages[at]);
    refused("a frame of another table", (0, 0));
    // The good bytes are still known.
    mem.put(at * PAGE, &b.pages[at]);
    let (right, full, again) = read(&t, &rows[0]);
    assert!(right.unwrap());
    assert_eq!((full, again), (0, 1));
}

/// Keys of every length around the 16-byte steps, up to the longest. The unit tests
/// of the key block break its rules one by one.
#[test]
fn keys_of_all_lengths_are_read() {
    let lens = (1..70).chain([127, 128, 129, 500, 1_007, 1_008, 1_009, 1_023, 1_024]);
    let mut rows: Vec<Row> = lens
        .map(|len| {
            let mut k = noise(len as u64, len);
            k[0] = len.min(255) as u8;
            row(k, 5, text(len as u64, 30))
        })
        .collect();
    rows.sort_by(|a, b| a.key.cmp(&b.key));
    let b = build(&rows, Codec::Simdlz, None);
    let (t, _) = open(&b);
    for r in &rows {
        assert!(read(&t, r).0.unwrap(), "a key of {}", r.key.len());
    }
}
