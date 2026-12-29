// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Growing lists `array<i64>`: a literal, `array<i64>.new()`, `push`, `pop`, `len`, `get`, `set`,
//! `v[i]`, `v[i] = x`, `for x in v`, a parameter and a result. The compiler marked `nblist01`
//! lowers them (`examples/mindc_mind/nb_list_walk.mind`); these checks only admit the forms. The
//! type of a list has one use in the source walk. The lowered module has the handle as an i64.

use super::types::{Callees, Cell, Check, Ty, equal, reject, value};
use crate::ast::{Node, TypeAnn};
use crate::ir::{IRModule, Instr};
use std::collections::BTreeMap;

/// `array<i64>`, or `array<R>` for a record `R` (`Records::list` asks if it is one). A list of
/// other elements keeps `lane.type.generic`.
pub(crate) fn is_list(ann: &TypeAnn) -> bool {
    matches!(ann, TypeAnn::Generic { name, args }
        if name == "array" && matches!(args.as_slice(), [TypeAnn::ScalarI64 | TypeAnn::Named(_)]))
}

/// The runtime functions that the lowering calls for a list, with their count of arguments.
pub(crate) const HELPERS: [(&str, usize); 6] = [
    ("vec_new", 0),
    ("vec_push", 2),
    ("vec_pop", 1),
    ("vec_len", 1),
    ("vec_get", 2),
    ("vec_set", 3),
];

/// The value of `list.name(args)` for a list of `cell`. `push` gives none: `v = v.push(x)` is
/// [`rebinds`].
pub(super) fn method(name: &str, args: &[Ty], cell: Cell) -> Check<Ty> {
    let of = cell.ty();
    let (params, result): (&[Ty], Ty) = match name {
        "push" => (&[of], Ty::Unit),
        "pop" => (&[], of),
        "len" | "length" => (&[], Ty::I64),
        "get" => (&[Ty::I64], of),
        "set" => (&[Ty::I64, of], Ty::Store),
        _ => return reject("lane.source.method_call"),
    };
    if args.len() != params.len() {
        return reject("lane.call.arity");
    }
    let mut pairs = args.iter().zip(params);
    pairs.try_for_each(|(&arg, &param)| equal(arg, param))?;
    Ok(result)
}

/// `name = name.push(x)`: the list again.
pub(super) fn rebinds(node: &Node) -> bool {
    matches!(node, Node::MethodCall { method, .. } if method == "push")
}

fn helper(name: &str, callees: &Callees) -> Option<usize> {
    let row = HELPERS.iter().find(|(n, _)| *n == name)?;
    callees.lookup(name).is_empty().then_some(row.1)
}

/// The IR type of a call of a runtime function: words in, a word out.
pub(super) fn ir_type(name: &str, args: &[Ty], callees: &Callees) -> Option<Ty> {
    let words = args.iter().all(|&a| value(a) == Ty::I64);
    (helper(name, callees)? == args.len() && words).then_some(Ty::I64)
}

/// The runtime functions that `ir` calls, and `sqrt`: terminal edges of the closure.
pub(super) fn edges(ir: &IRModule, callees: &Callees) -> BTreeMap<String, usize> {
    fn walk(body: &[Instr], callees: &Callees, out: &mut BTreeMap<String, usize>) {
        for instr in body {
            if let Instr::Call { name, .. } = instr {
                let sqrt = callees.is_sqrt(name).then_some(1);
                out.extend(helper(name, callees).or(sqrt).map(|n| (name.clone(), n)));
            }
            for inner in crate::ir::instr_bodies(instr) {
                walk(inner, callees, out);
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(&ir.instrs, callees, &mut out);
    out
}
