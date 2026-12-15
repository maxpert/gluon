//! Hand-built stores for slice 049d's fixed cases (§4.4, §4.5, §4.6,
//! §4.7): tables written by 049a's reference encoder
//! (`rdel_fmt_util::section::rd_table`) at chosen levels, with chosen
//! entries and fragments, added by one hand-written manifest edit
//! (`rdel_fmt_util::store`). Nothing here calls the engine's writers.
//!
//! Included by path, beside `g1_util`, `g2_util`, `g3a_util`, `g3b_util`,
//! `rdel_fmt_util` and `rdel_util`:
//!
//! ```ignore
//! #[path = "rdel_e2e_util/built.rs"]
//! mod built;
//! ```

#![allow(dead_code)]

use gluon_storage::fs::SimFs;
use gluon_storage::key::Seq;
use gluon_storage::manifest::TableMeta;
use gluon_storage::table2::Table2Options;

use crate::g1_util::{Kind, Model as PModel, cfg};
use crate::g3a_util::topts;
use crate::rdel_e2e_util::model::{Model, Op};
use crate::rdel_fmt_util::section::rd_table;
use crate::rdel_fmt_util::store::{self, Placed, Wal};
use crate::rdel_fmt_util::{Frag, fr};

/// One table to place.
#[derive(Debug, Clone)]
pub struct Spec {
    pub level: u8,
    pub number: u64,
    /// `(key, seq, value)`; `None` is a point tombstone.
    pub entries: Vec<(Vec<u8>, Seq, Option<Vec<u8>>)>,
    /// Canonical fragments.
    pub frags: Vec<Frag>,
}

pub fn spec(level: u8, number: u64) -> Spec {
    Spec {
        level,
        number,
        entries: Vec::new(),
        frags: Vec::new(),
    }
}

impl Spec {
    pub fn put(mut self, k: &[u8], seq: Seq, v: &[u8]) -> Spec {
        self.entries.push((k.to_vec(), seq, Some(v.to_vec())));
        self
    }

    pub fn del(mut self, k: &[u8], seq: Seq) -> Spec {
        self.entries.push((k.to_vec(), seq, None));
        self
    }

    pub fn frag(mut self, s: &[u8], e: Option<&[u8]>, seqs: &[Seq]) -> Spec {
        self.frags.push(fr(s, e, seqs));
        self
    }
}

pub fn table_options() -> Table2Options {
    topts(cfg(0, 0, 75, 128, 2))
}

/// A store holding `specs` (and nothing else), with `last_seq` its last
/// sequence and one empty WAL segment; the records written, by number.
pub fn store(specs: &[Spec], last_seq: Seq) -> (SimFs, Vec<(u8, TableMeta)>) {
    let (fs, ident) = store::base_store();
    let mut placed = Vec::new();
    let mut metas = Vec::new();
    for s in specs {
        let mut pm = PModel::default();
        for (k, q, v) in &s.entries {
            match v {
                Some(v) => pm.put(k, *q, Kind::Value, v),
                None => pm.put(k, *q, Kind::Tombstone, b""),
            }
        }
        let t = rd_table(
            &pm,
            &table_options(),
            store::table_id(&ident, s.number),
            &s.frags,
        );
        store::write_table(&fs, s.number, &t.pages);
        let meta = t.meta();
        placed.push(Placed {
            level: s.level,
            meta: meta.clone(),
            tag8: meta.rd.is_some(),
        });
        metas.push((s.level, meta));
    }
    store::add_tables(&fs, &placed, &[], last_seq, Wal::Empty(90));
    (fs, metas)
}

/// The model of `specs`: every entry and every sequence of every
/// fragment, as facts.
pub fn model(specs: &[Spec]) -> Model {
    let mut facts = Vec::new();
    for s in specs {
        for (k, q, v) in &s.entries {
            let op = match v {
                Some(v) => Op::Put(k.clone(), v.clone()),
                None => Op::Del(k.clone()),
            };
            facts.push((op, *q));
        }
        for f in &s.frags {
            for &q in &f.seqs {
                facts.push((Op::Range(f.start.clone(), f.end.clone()), q));
            }
        }
    }
    let mut m = Model::default();
    m.apply_facts(facts);
    m
}
