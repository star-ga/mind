// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2401 for a `break` or a `continue` that no loop holds in its body.
//!
//! The condition of a `while` and the range of a `for` are no part of the body, so an exit there
//! belongs to the loop around. A function and a closure begin without a loop.
//
// Rust today; the native compiler in MIND has the rule in `examples/mindc_mind/main.mind`.

use super::Refusal;
use crate::ast::{Module, Node};
use crate::type_checker::nerve_walk::for_each_child;

pub(super) fn refusals(module: &Module) -> Vec<Refusal> {
    let mut found = Vec::new();
    let items = module.items.iter().map(|item| (item, false));
    let mut work: Vec<(&Node, bool)> = items.collect();
    while let Some((node, held)) = work.pop() {
        let (heads, body, inside): (Vec<&Node>, &[Node], bool) = match node {
            Node::Break { span } | Node::Continue { span } if !held => {
                let word = match node {
                    Node::Break { .. } => "break",
                    _ => "continue",
                };
                found.push(Refusal {
                    code: "E2401",
                    message: format!("`{word}` stands in the body of no loop"),
                    help: "it ends or goes on with the loop whose body holds it, and the condition \
                           of a `while` is no part of the body: write the test in the body, as \
                           `if c { break; }`",
                    span: *span,
                });
                continue;
            }
            Node::While { cond, body, .. } => (vec![&**cond], &**body, true),
            Node::For {
                start, end, body, ..
            } => (vec![&**start, &**end], &**body, true),
            Node::ForEach {
                collection, body, ..
            } => (vec![&**collection], &**body, true),
            Node::FnDef(def, _) => (Vec::new(), &*def.body, false),
            Node::Closure(data, _) => (Vec::new(), &*data.body, false),
            _ => {
                for_each_child(node, &mut |child| work.push((child, held)));
                continue;
            }
        };
        work.extend(heads.into_iter().map(|head| (head, held)));
        work.extend(body.iter().map(|stmt| (stmt, inside)));
    }
    found
}
