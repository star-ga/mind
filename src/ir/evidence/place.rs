// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Whether each read and write of raw memory goes to a place that is decided
//! (docs/determinism.md, "Raw memory"): a block that the same function made, at a constant
//! inside of it. One walk in wire order; what is not decided is `not_proven`.
//! This file retires when the label comes from the classifier that is written in MIND.

use std::collections::{BTreeMap, BTreeSet};

use super::super::origin::roles;
use crate::ir::verify::expose_region_definitions;
use crate::ir::{BinOp, IRModule, Instr, ValueId, instr_bodies};

const HEAP: i64 = 1 << 30; // the memory of a native program: no block has this size

/// What is known of a value.
#[cfg_attr(not(feature = "std-surface"), allow(dead_code))]
enum Fact {
    Number(i64),
    /// The value plus a constant.
    At(ValueId, i64),
    /// What a load at the value plus a constant gave.
    Loaded(ValueId, i64),
    Text,
    /// The size, and each cell that was written: as a whole or in parts.
    Block(i64, BTreeMap<i64, bool>),
}
use Fact::*;

#[derive(Default)]
struct Walk<'a> {
    facts: BTreeMap<ValueId, Fact>,
    records: usize,
    /// Each function that only reads a word of its record, with the offset ([`field_read`]).
    reads: BTreeMap<&'a str, Option<i64>>,
    /// The record parameter of such a function, while its body is walked.
    record: Option<ValueId>,
}

/// The offset, when the function is one of std (`std.<module>/<name>`) whose body is one load
/// of 8 bytes of its one parameter at a constant, and gives that back. Its parameter is taken
/// as a record of three words in its body, and each call is judged as the load that it is.
fn field_read(instr: &Instr) -> Option<i64> {
    let Instr::FnDef {
        name,
        params,
        ret_id,
        body,
        ..
    } = instr
    else {
        return None;
    };
    let [(_, record)] = params[..] else {
        return None;
    };
    let (mut at, mut offset, mut number, mut got, mut back) = (record, 0, None, None, *ret_id);
    let mut returned = false;
    for instr in body {
        match instr {
            // A `return` ends the form.
            _ if returned => return None,
            Instr::Param { dst, .. } if *dst == record => {}
            Instr::ConstI64(dst, n) if number.is_none() => number = Some((*dst, *n)),
            Instr::BinOp {
                dst,
                op: BinOp::Add,
                lhs,
                rhs,
            } if *lhs == record && at == record => {
                (at, offset) = (*dst, number.filter(|n| n.0 == *rhs)?.1);
            }
            Instr::Call {
                dst, name, args, ..
            } if got.is_none() && name == "__mind_load_i64" && args[..] == [at] => got = Some(*dst),
            Instr::Return { value } => (back, returned) = (*value, true),
            _ => return None,
        }
    }
    let ours = name.starts_with("std.") && name.contains('/');
    (ours && got.is_some() && back == got && matches!(offset, 0 | 8 | 16)).then_some(offset)
}

impl<'a> Walk<'a> {
    fn number(&self, id: &ValueId) -> Option<i64> {
        match self.facts.get(id) {
            Some(&Number(n)) => Some(n),
            _ => None,
        }
    }

    fn text(&self, id: &ValueId) -> bool {
        matches!(self.facts.get(id), Some(Text))
    }

    /// The value and the constant whose sum `id` is. A value plus 0 is the value.
    fn place(&self, id: ValueId) -> (ValueId, i64) {
        let at = |id| match self.facts.get(&id) {
            Some(&At(base, k)) => (base, k),
            _ => (id, 0),
        };
        let (base, k) = at(id);
        match at(base) {
            (same, 0) => (same, k),
            _ => (base, k),
        }
    }

    /// A row of 32 bytes. It writes at its first address, in parts, and gives it back.
    fn wide(&mut self, dst: ValueId, args: &[ValueId]) -> bool {
        let inside = |&(base, k): &(ValueId, i64)| {
            let block = self.facts.get(&base);
            k >= 0 && k % 32 == 0 && matches!(block, Some(Block(size, _)) if k <= size - 32)
        };
        let places: Vec<_> = args.iter().map(|id| self.place(*id)).collect();
        let (base, k) = places[0];
        if !places.iter().all(inside) || k >= 480 {
            return false;
        }
        if k == 0 {
            self.facts.insert(dst, At(base, 0));
        }
        let Some(Block(_, cells)) = self.facts.get_mut(&base) else {
            return false;
        };
        (k / 8..k / 8 + 4).all(|cell| !*cells.entry(cell).or_insert(false))
    }

    /// A load or a store of `width` bytes at the address `at`.
    fn cell(&mut self, dst: ValueId, at: ValueId, width: i64, store: bool) -> bool {
        self.cell_at(dst, self.place(at), width, store)
    }

    fn cell_at(
        &mut self,
        dst: ValueId,
        (base, k): (ValueId, i64),
        width: i64,
        store: bool,
    ) -> bool {
        let whole = width == 8;
        let inside = |size| k >= 0 && k % width == 0 && k <= size - width;
        let decided = match self.facts.get_mut(&base) {
            Some(Text) => whole && !store && inside(24),
            Some(Block(size, _)) if !store => inside(*size),
            Some(Block(size, cells)) if inside(*size) && (whole || k < 504) => {
                *cells.entry(k / 8).or_insert(whole) == whole
            }
            _ => false,
        };
        self.facts.insert(dst, Loaded(base, k));
        decided
    }

    fn call(&mut self, dst: ValueId, name: &str, args: &[ValueId]) -> bool {
        if let Some(&Some(offset)) = self.reads.get(name) {
            let &[record] = args else {
                return false;
            };
            let (base, k) = self.place(record);
            let at = k.checked_add(offset);
            return at.is_some_and(|k| self.cell_at(dst, (base, k), 8, false));
        }
        // A callee without a row has a body, or `origin::outside_names` has it.
        let Some(row) = roles().get(name) else {
            return true;
        };
        let letters = row.trim_start_matches(['A', 'U', '-']);
        let part = (58 - i64::from(name.as_bytes()[name.len() - 1])) / 2; // i32: 4, i16: 2, i8: 1
        match (letters, args) {
            _ if letters.len() != args.len() => false,
            ("l", [at]) => self.cell(dst, *at, 8, false),
            ("L", [at]) => self.cell(dst, *at, part, false),
            ("kx", [at, _]) => self.cell(dst, *at, 8, true),
            ("Kx", [at, _]) => self.cell(dst, *at, part, true),
            (_, [size]) if matches!(name, "__mind_alloc" | "__mind_alloc_checked") => {
                let size = self.number(size).filter(|n| (1..HEAP).contains(n));
                let block = size.map(|n| self.facts.insert(dst, Block(n, BTreeMap::new())));
                block.is_some()
            }
            (_, [p, n]) if name == "print_bytes" => match (self.facts.get(p), self.facts.get(n)) {
                (Some(Loaded(a, 0)), Some(Loaded(b, 8))) => a == b && self.text(a),
                _ => false,
            },
            _ if letters.starts_with('p') => self.wide(dst, args),
            // A constant below 0 ends the program before it reads (`extern_classify`).
            (_, [slot]) if name == "__mind_argv" => self.number(slot).is_some_and(|n| n < 0),
            _ if row.starts_with('A') || name.starts_with("__mind_region_") => false,
            _ => (args.iter().zip(letters.chars()))
                .all(|(id, l)| "smv".contains(l) || l == 't' && self.text(id)),
        }
    }

    /// Whether the record itself is decided; what it makes is kept.
    fn record(&mut self, instr: &Instr) -> bool {
        let (dst, fact) = match instr {
            Instr::FnDef { name, params, .. } => {
                self.facts.clear();
                let read = matches!(self.reads.get(name.as_str()), Some(Some(_)));
                self.record = params.first().filter(|_| read).map(|p| p.1);
                self.facts.extend(self.record.map(|id| (id, Text)));
                return true;
            }
            // A parameter record names a value that the caller gave.
            Instr::Param { dst, .. } => {
                if self.record != Some(*dst) {
                    self.facts.remove(dst);
                }
                return true;
            }
            Instr::ConstI64(dst, n) => (dst, Number(*n)),
            Instr::BinOp { dst, op, lhs, rhs } => match (op, self.number(lhs), self.number(rhs)) {
                (BinOp::Add, _, Some(k)) => (dst, At(*lhs, k)),
                (BinOp::Mul, Some(x @ 0..HEAP), Some(y @ 0..HEAP)) => (dst, Number(x * y)),
                _ => return true,
            },
            Instr::Call {
                dst, name, args, ..
            } => return self.call(*dst, name, args),
            #[cfg(feature = "std-surface")]
            Instr::ConstStr { dst, .. } => (dst, Text),
            #[cfg(feature = "std-surface")]
            Instr::While { init_ids, .. } => {
                // Inside of the loop the start id of a variable names the variable.
                init_ids.iter().for_each(|id| drop(self.facts.remove(id)));
                return true;
            }
            #[cfg(feature = "std-surface")]
            Instr::Region { alloc_ids, .. } => return alloc_ids.is_empty(),
            #[cfg(feature = "std-surface")]
            Instr::VecLoad { .. } | Instr::VecLoadI32 { .. } | Instr::VecStore { .. } => {
                return false;
            }
            // The base of an element access is an array: no number, no place in raw memory.
            #[cfg(feature = "std-surface")]
            Instr::ArrayLoad { base, .. } | Instr::ArrayStore { base, .. } => {
                let fact = self.facts.get(base);
                return !matches!(fact, Some(Number(_) | At(..) | Text | Block(..)));
            }
            _ => return true,
        };
        self.facts.insert(*dst, fact);
        true
    }

    /// Nothing is known any more of an id that these records define or restate.
    fn forget(&mut self, body: &[Instr]) {
        for instr in body {
            let mut ids = BTreeSet::new();
            expose_region_definitions(instr, &mut ids);
            ids.iter().for_each(|id| drop(self.facts.remove(id)));
            if !matches!(instr, Instr::FnDef { .. }) {
                let parts = instr_bodies(instr).into_iter();
                parts.for_each(|part| self.forget(part));
            }
        }
    }

    /// Nothing is known at the start of a function (`record`) and behind it.
    fn stream(&mut self, body: &[Instr]) -> bool {
        body.iter().all(|instr| {
            self.records += 1;
            let decided = self.record(instr)
                && instr_bodies(instr)
                    .into_iter()
                    .enumerate()
                    .all(|(n, part)| {
                        let decided = self.stream(part);
                        if n > 0 {
                            self.forget(part); // a side or a loop body says nothing outside of it
                        }
                        decided
                    });
            if matches!(instr, Instr::FnDef { .. }) {
                (self.record, self.facts) = (None, BTreeMap::new());
            }
            // Its merges, exit ids and result can restate an id, also with empty sides.
            #[cfg(feature = "std-surface")]
            if matches!(
                instr,
                Instr::If { .. } | Instr::While { .. } | Instr::Region { .. }
            ) {
                self.forget(std::slice::from_ref(instr));
            }
            decided
        })
    }
}

/// The first record, in wire order, that reads or writes memory at a place that is not decided.
pub fn first_open_place(module: &IRModule) -> Option<usize> {
    let mut walk = Walk::default();
    let mut todo = vec![module.instrs.as_slice()];
    while let Some(stream) = todo.pop() {
        for instr in stream {
            if let Instr::FnDef { name, .. } = instr {
                // Two bodies with one name: each call is such a read only when both are the same.
                let offset = field_read(instr);
                let known = walk.reads.entry(name).or_insert(offset);
                *known = known.filter(|k| Some(*k) == offset);
            }
            todo.extend(instr_bodies(instr));
        }
    }
    let decided = walk.stream(&module.instrs);
    (!decided).then(|| walk.records - 1)
}
