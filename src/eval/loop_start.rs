// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The start of a loop where two variables have one value, in lowering.
//!
//! `let mut x = y` gives both names one value id, and the body of a loop writes a variable that
//! it carries as the id of its value before the loop. A read of `y` in the loop would then give
//! the changed `x`. So a carried variable gets an id of its own before the loop when the loop
//! reads another name with that id.
//!
//! An `if`, an inner loop and an exit hand on a carried variable that no expression reads. They
//! keep its name in the IR, and the MLIR text takes the value by that name
//! (`src/mlir/loop_names.rs`): that needs no other id, so the canonical bytes stay.

use std::collections::HashSet;

use super::HashMap;
use super::assigned::{self, Of};
use crate::ast::{Literal, Node, Span};
use crate::eval::closures::node_children_ref;
use crate::ir::{BinOp, IRModule, Instr, ValueId};

/// Does an expression in `node` read one of `names`? `node_children_ref` lists every child of
/// every node, so no form is left out. The target of an assignment is not a read.
pub(super) fn reads(node: &Node, names: &HashSet<String>) -> bool {
    match node {
        Node::Lit(Literal::Ident(name), _) => names.contains(name),
        _ => node_children_ref(node)
            .into_iter()
            .any(|child| reads(child, names)),
    }
}

/// The variables as the loop starts with them. `is_handle` tells that a variable is a handle of a
/// collection: a store of an element changes the shared collection, not the variable.
pub(super) fn separate(
    cond: &Node,
    body: &[Node],
    env: &HashMap<String, ValueId>,
    ir: &mut IRModule,
    is_handle: impl Fn(&str, Span, &IRModule) -> bool,
) -> HashMap<String, ValueId> {
    let mut arrays = assigned::in_list(body, Of::Array);
    arrays.retain(|name| env.contains_key(name) && !is_handle(name, cond.span(), ir));
    let mut carried = assigned::in_list(body, Of::VariableOrLocal);
    carried.extend(arrays.iter().cloned());
    // One order for every run.
    carried.sort();
    carried.dedup();
    let mut start = env.clone();
    for name in carried {
        let Some(id) = start.get(&name).copied() else {
            continue;
        };
        let others: HashSet<String> = start
            .iter()
            .filter(|(other, value)| **other != name && **value == id)
            .map(|(other, _)| other.clone())
            .collect();
        let read = !others.is_empty()
            && (reads(cond, &others) || body.iter().any(|stmt| reads(stmt, &others)));
        if read {
            let own = copy(id, arrays.contains(&name), ir);
            start.insert(name, own);
        }
    }
    start
}

/// The value `id` under an id of its own: `id + 0`, and for a fixed array the array with its own
/// first element stored again.
fn copy(id: ValueId, array: bool, ir: &mut IRModule) -> ValueId {
    let zero = ir.fresh();
    ir.instrs.push(Instr::ConstI64(zero, 0));
    let first = array.then(|| ir.fresh());
    let dst = ir.fresh();
    ir.instrs.extend(first.map(|dst| Instr::ArrayLoad {
        dst,
        base: id,
        index: zero,
    }));
    ir.instrs.push(match first {
        Some(value) => Instr::ArrayStore {
            dst,
            base: id,
            index: zero,
            value,
        },
        None => Instr::BinOp {
            dst,
            op: BinOp::Add,
            lhs: id,
            rhs: zero,
        },
    });
    dst
}

#[cfg(test)]
#[path = "loop_start_tests.rs"]
mod tests;
