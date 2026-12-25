// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Whether a module can show a memory address (docs/determinism.md, "Memory addresses").
//! One memory for the whole module; flags follow the values along edges until nothing changes.
//! A callee with no body and no role gives no hit: `origin::outside_names` has it (`not_proven`).
//! This file retires when the label comes from the classifier that is written in MIND.

use std::collections::{BTreeMap, BTreeSet};

use super::super::{ScopeConsts, origin::roles};
use crate::ir::{BinOp, IRModule, Instr, ValueId, instr_bodies, instruction_dst};
use crate::opt::ir_canonical::instruction_operands;

const ADDRESS: u8 = 1; // an address as it was given
const MADE: u8 = 2; // a value made from an address
const OUTSIDE: u8 = 4; // a value that no record of the module made
const TEXT: u8 = 8; // the record of a text literal
const LENGTH: u8 = 16; // the place of the length in such a record
const GIVEN: u8 = ADDRESS | MADE;
const DECIDES: u8 = MADE | OUTSIDE;
const SHOWN: u8 = GIVEN | OUTSIDE;
const MEMORY: usize = 0;

/// What flows from one node to another.
#[derive(Clone, Copy)]
enum Edge {
    Copy,
    Mix,
    Field,
    Zero,
    Load,
}

fn through(edge: Edge, f: u8) -> u8 {
    let when = |on: bool, bit: u8| if on { bit } else { 0 };
    let made = f & OUTSIDE | when(f & GIVEN != 0, MADE);
    match edge {
        Edge::Copy => f,
        Edge::Zero => f & DECIDES,
        Edge::Load => f & OUTSIDE | when(f & TEXT != 0, ADDRESS),
        Edge::Mix => made | when(f & (TEXT | LENGTH) != 0, TEXT),
        Edge::Field => {
            let moved = f & LENGTH != 0 || f & (TEXT | MADE) == TEXT | MADE;
            made | when(f & TEXT != 0, LENGTH) | when(moved, TEXT)
        }
    }
}

/// A value is (none, scope, id), a parameter (function, 0, number), a result (function, 1, 0).
type Key<'a> = (Option<&'a str>, usize, usize);
/// The start value of each variable of the innermost loop.
type Live<'a> = BTreeMap<&'a str, usize>;

#[derive(Default)]
struct Scan<'a> {
    flags: Vec<u8>,
    edges: Vec<Vec<(usize, Edge)>>,
    slots: BTreeMap<Key<'a>, usize>,
    defined: BTreeSet<&'a str>,
    uses: Vec<(usize, Option<&'a str>, usize, u8)>,
    records: usize,
    scope: usize,
    function: Option<&'a str>,
    consts: ScopeConsts,
}

impl<'a> Scan<'a> {
    fn node(&mut self) -> usize {
        self.flags.push(0);
        self.edges.push(Vec::new());
        self.flags.len() - 1
    }

    fn slot(&mut self, key: Key<'a>) -> usize {
        let next = self.flags.len();
        let v = *self.slots.entry(key).or_insert(next);
        if v == next {
            self.node();
        }
        v
    }

    fn val(&mut self, id: &ValueId) -> usize {
        self.slot((None, self.scope, id.0))
    }

    fn edge(&mut self, a: usize, b: usize, edge: Edge) {
        self.edges[a].push((b, edge));
    }

    fn join(&mut self, a: &ValueId, b: &ValueId, edge: Edge) {
        let (a, b) = (self.val(a), self.val(b));
        self.edge(a, b, edge);
    }

    fn see(&mut self, v: usize, mask: u8) {
        self.uses.push((self.records - 1, self.function, v, mask));
    }

    fn see_value(&mut self, id: &ValueId, mask: u8) {
        let v = self.val(id);
        self.see(v, mask);
    }

    /// A node with the content of the memory at the place `p`.
    fn load(&mut self, p: usize) -> usize {
        let t = self.node();
        self.edge(p, t, Edge::Load);
        self.edge(MEMORY, t, Edge::Copy);
        t
    }

    fn result(&mut self, id: &ValueId) {
        let v = self.val(id);
        if let Some(name) = self.function {
            let to = self.slot((Some(name), 1, 0));
            self.edge(v, to, Edge::Copy);
        }
        // Without `main` a caller outside of the file reads the result of each function of it.
        let entry = |f: &str| f == "main" || !(self.defined.contains("main") || f.contains('/'));
        if self.function.is_none_or(entry) {
            self.see(v, SHOWN);
        }
    }

    fn param(&mut self, number: usize, id: &ValueId) {
        if let Some(name) = self.function {
            let (p, v) = (self.slot((Some(name), 0, number)), self.val(id));
            self.edge(p, v, Edge::Copy);
            let given = name == "main" && number > 0; // behind `argc`: places that no record made
            self.flags[v] |= if given { ADDRESS | OUTSIDE } else { 0 };
        }
    }

    /// The constant that every definition of `id` gives. The start value of a loop variable is none.
    fn constant(&self, id: &ValueId) -> Option<i64> {
        let known = self.consts.provable(*id);
        known.filter(|_| !self.consts.carried.contains(id))
    }

    fn stream(&mut self, instrs: &'a [Instr], live: &Live<'a>) {
        for instr in instrs {
            self.records += 1;
            self.record(instr, live);
        }
    }

    fn record(&mut self, instr: &'a Instr, live: &Live<'a>) {
        use Instr::*;
        let parts = instr_bodies(instr);
        #[cfg_attr(not(feature = "std-surface"), allow(unused_mut))]
        let mut own: Option<Live<'a>> = None;
        match instr {
            FnDef {
                name,
                params,
                ret_id,
                body,
                ..
            } => {
                let ids: Vec<ValueId> = params.iter().map(|p| p.1).collect();
                let consts = ScopeConsts::for_scope(body, &ids);
                let consts = std::mem::replace(&mut self.consts, consts);
                let outer = (self.scope, self.function);
                (self.scope, self.function) = (self.records, Some(name.as_str()));
                ids.iter().enumerate().for_each(|(i, id)| self.param(i, id));
                ret_id.iter().for_each(|id| self.result(id));
                self.stream(body, &Live::new());
                (self.scope, self.function) = outer;
                self.consts = consts;
                return;
            }
            BinOp { dst, op, lhs, rhs } => self.binop(dst, *op, lhs, rhs),
            Call {
                dst, name, args, ..
            } => self.call(dst, name, args),
            Return { value } => value.iter().for_each(|id| self.result(id)),
            Param { dst, index, .. } => self.param(*index, dst),
            // In a file with `main` a value of the top level is no result of the program.
            Output(id) if self.function.is_none() && self.defined.contains("main") => {
                let _ = id;
            }
            Output(id) => self.see_value(id, SHOWN),
            #[cfg(feature = "std-surface")]
            ConstArray { dst, .. } | ConstStr { dst, .. } => {
                let v = self.val(dst);
                let text = matches!(instr, ConstStr { .. });
                self.flags[v] |= if text { ADDRESS | TEXT } else { ADDRESS };
            }
            #[cfg(feature = "std-surface")]
            ArrayLoad { dst, base, index } => {
                self.see_value(index, SHOWN);
                let (b, d) = (self.val(base), self.val(dst));
                let c = self.load(b);
                self.edge(c, d, Edge::Copy);
            }
            #[cfg(feature = "std-surface")]
            ArrayStore {
                dst,
                base,
                index,
                value,
            } => {
                self.see_value(index, SHOWN);
                self.see_value(base, OUTSIDE);
                let v = self.val(value);
                self.edge(v, MEMORY, Edge::Copy);
                self.join(base, dst, Edge::Copy);
            }
            #[cfg(feature = "std-surface")]
            While {
                cond_id,
                live_vars,
                init_ids,
                exit_ids,
                ..
            } => {
                self.see_value(cond_id, DECIDES);
                let vars = own.insert(Live::new());
                for ((name, _), init) in live_vars.iter().zip(init_ids) {
                    let i = self.val(init);
                    vars.entry(name).or_insert(i);
                }
                let ends = init_ids.iter().zip(exit_ids);
                for ((_, post), (init, exit)) in live_vars.iter().zip(ends) {
                    self.join(post, init, Edge::Copy);
                    self.join(init, exit, Edge::Copy);
                }
            }
            #[cfg(feature = "std-surface")]
            Break { live: values } | Continue { live: values } => {
                for (name, id) in values {
                    let (v, start) = (self.val(id), live.get(name.as_str()));
                    start.iter().for_each(|i| self.edge(v, **i, Edge::Copy));
                }
            }
            #[cfg(feature = "std-surface")]
            If {
                cond_id,
                then_result,
                else_result,
                dst,
                merges,
                ..
            } => {
                self.see_value(cond_id, DECIDES);
                let left = |i: &Instr| matches!(i, Return { .. } | Break { .. } | Continue { .. });
                let value = (*dst, *then_result, *else_result);
                for (to, a, b) in std::iter::once(&value).chain(merges) {
                    for (part, id) in [(parts[1], a), (parts[2], b)] {
                        if !part.iter().any(left) {
                            self.join(id, to, Edge::Copy);
                        }
                    }
                }
            }
            ConstI64(..) | ConstF64(..) | ConstTensor(..) | ConstDenseTensor { .. } => {}
            #[cfg(feature = "std-surface")]
            Region { .. } | ExternFnDecl { .. } => {}
            Sum { .. } | Mean { .. } | Relu { .. } | ReluGrad { .. } => self.operands(instr),
            Reshape { .. } | ExpandDims { .. } | Squeeze { .. } => self.operands(instr),
            Transpose { .. } | Index { .. } | Slice { .. } => self.operands(instr),
            Gather { .. } | SparseAttr { .. } | Dot { .. } => self.operands(instr),
            MatMul { .. } | Conv2d { .. } => self.operands(instr),
            Conv2dGradInput { .. } | Conv2dGradFilter { .. } => self.operands(instr),
            #[cfg(feature = "std-surface")]
            VecLoad { .. } | VecLoadI32 { .. } | VecStore { .. } => self.operands(instr),
            #[cfg(feature = "std-surface")]
            VecFma { .. } | VecMulAddQ16 { .. } => self.operands(instr),
            #[cfg(feature = "std-surface")]
            VecReduceAdd { .. } | VecReduceAddI64 { .. } => self.operands(instr),
        }
        let live = own.as_ref().unwrap_or(live);
        parts.into_iter().for_each(|part| self.stream(part, live));
    }

    /// A record with no rule of its own shows an address and makes its result from the operands.
    fn operands(&mut self, instr: &Instr) {
        for id in instruction_operands(instr) {
            self.see_value(&id, GIVEN);
            let dst = instruction_dst(instr);
            dst.iter().for_each(|dst| self.join(&id, dst, Edge::Mix));
        }
    }

    fn binop(&mut self, dst: &ValueId, op: BinOp, lhs: &ValueId, rhs: &ValueId) {
        use BinOp::*;
        let (x, y) = (self.constant(lhs), self.constant(rhs));
        let zero = |k| if k == Some(0) { Edge::Zero } else { Edge::Mix };
        let (one, two) = match op {
            Add if matches!(y, Some(8 | 16)) => (Edge::Field, Edge::Mix),
            // Only a test for equality with 0 is the null test: an order test can read the
            // sign bit of a part of the address.
            Eq | Ne => (zero(y), zero(x)),
            _ => (Edge::Mix, Edge::Mix),
        };
        self.join(lhs, dst, one);
        self.join(rhs, dst, two);
        if matches!(op, Div | Mod) {
            self.see_value(rhs, SHOWN);
        }
    }

    fn call(&mut self, dst: &ValueId, name: &'a str, args: &[ValueId]) {
        let d = self.val(dst);
        let args: Vec<usize> = args.iter().map(|id| self.val(id)).collect();
        let own = self.defined.contains(name);
        if own {
            for (i, a) in args.iter().enumerate() {
                let p = self.slot((Some(name), 0, i));
                self.edge(*a, p, Edge::Copy);
            }
            let r = self.slot((Some(name), 1, 0));
            self.edge(r, d, Edge::Copy);
        }
        let Some(&row) = roles().get(name) else {
            return;
        };
        let letters = row.trim_start_matches(['A', 'U', '-']);
        if letters.len() != args.len() {
            let shown = args.iter().filter(|_| !own);
            shown.for_each(|a| self.see(*a, SHOWN));
            self.flags[d] |= if own { 0 } else { OUTSIDE };
            return;
        }
        let first = |letter, flag| if row.starts_with(letter) { flag } else { 0 };
        self.flags[d] |= first('A', ADDRESS) | first('U', OUTSIDE);
        for (&a, letter) in args.iter().zip(letters.chars()) {
            let whole = letter.is_lowercase();
            let part = if whole { Edge::Copy } else { Edge::Mix };
            if matches!(letter, 'v' | 'p') {
                self.edge(a, d, Edge::Copy);
            }
            match letter {
                'x' | 'v' => {}
                'm' => self.edge(a, d, Edge::Mix),
                'r' => {
                    let c = self.load(a);
                    self.see(c, SHOWN);
                }
                't' => {
                    self.see(a, DECIDES);
                    self.see(MEMORY, SHOWN);
                }
                'c' | 'p' => {
                    self.edge(a, MEMORY, Edge::Load);
                    self.edge(MEMORY, MEMORY, Edge::Mix);
                }
                'l' | 'L' => {
                    let c = self.load(a);
                    self.edge(c, d, part);
                }
                'k' | 'K' => {
                    self.see(a, OUTSIDE);
                    self.edge(args[1], MEMORY, part);
                }
                _ => self.see(a, SHOWN),
            }
        }
    }

    fn flow(&mut self) {
        let mut todo: Vec<usize> = (0..self.flags.len()).collect();
        while let Some(v) = todo.pop() {
            for &(w, edge) in &self.edges[v] {
                let f = self.flags[w] | through(edge, self.flags[v]);
                if f != self.flags[w] {
                    self.flags[w] = f;
                    todo.push(w);
                }
            }
        }
    }
}

/// The first record, in wire order, that can show an address, and its function, or `""`.
pub fn first_shown_address(module: &IRModule) -> Option<(usize, String)> {
    let mut scan = Scan::default();
    scan.node();
    let mut todo = vec![module.instrs.as_slice()];
    while let Some(stream) = todo.pop() {
        for instr in stream {
            if let Instr::FnDef { name, .. } = instr {
                scan.defined.insert(name);
            }
            todo.extend(instr_bodies(instr));
        }
    }
    scan.consts = ScopeConsts::for_scope(&module.instrs, &[]);
    scan.stream(&module.instrs, &Live::new());
    scan.flow();
    let hit = scan.uses.iter().find(|u| scan.flags[u.2] & u.3 != 0);
    hit.map(|u| (u.0, u.1.unwrap_or("").into()))
}
