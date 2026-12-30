// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2401 for a `break` or a `continue` that no loop holds in its body.
//!
//! The condition of a `while` and the range of a `for` are no part of the body. An exit in a range
//! belongs to the loop around. One in the condition of a `while` that assigns a variable ends or goes
//! on with that `while`, with a warning until 0.11. A function and a closure begin without a loop.
//
// Rust today; the native compiler in MIND has the rule in `examples/mindc_mind/main.mind`.

use super::Refusal;
use crate::ast::{Module, Node};
use crate::diagnostics::VALUE_CHANGE_CODE;
use crate::eval::operand_order::effects;
use crate::type_checker::nerve_walk::for_each_child;

/// The one switch: `true` turns the warning of an exit in a condition into the refusal of 0.11.
const HEAD_IS_REFUSED: bool = false;

/// What holds an exit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    /// No loop.
    Nothing,
    /// The condition of a `while`; `true`: it runs in the body of that loop.
    Head(bool),
    Body,
}

const HELP: &str = "it ends or goes on with the loop whose body holds it, and the condition of a \
                    `while` is no part of the body: write the test in the body, as `if c { break; }`";

fn refusal(exit: &Node, held: Held) -> Option<Refusal> {
    let (word, does) = match exit {
        Node::Break { .. } => ("break", "ends"),
        _ => ("continue", "goes on with"),
    };
    let head =
        format!("`{word}` stands in the condition of a `while`, which is no part of the body");
    let (code, message) = match held {
        Held::Body => return None,
        Held::Nothing => ("E2401", format!("`{word}` stands in the body of no loop")),
        Held::Head(runs) if !runs || HEAD_IS_REFUSED => ("E2401", head),
        Held::Head(_) => {
            let now = format!("it {does} this loop now, and release 0.11 refuses it (E2401)");
            (VALUE_CHANGE_CODE, format!("{head}: {now}"))
        }
    };
    Some(Refusal {
        code,
        message,
        help: HELP,
        span: exit.span(),
    })
}

pub(super) fn refusals(module: &Module) -> Vec<Refusal> {
    let mut found = Vec::new();
    let items = module.items.iter().map(|item| (item, Held::Nothing));
    let mut work: Vec<(&Node, Held)> = items.collect();
    while let Some((node, held)) = work.pop() {
        let (heads, body, inside): (Vec<&Node>, &[Node], Held) = match node {
            Node::Break { .. } | Node::Continue { .. } => {
                found.extend(refusal(node, held));
                continue;
            }
            Node::While { cond, body, .. } => {
                work.push((&**cond, Held::Head(!effects(cond).is_empty())));
                (Vec::new(), &**body, Held::Body)
            }
            Node::For {
                start, end, body, ..
            } => (vec![&**start, &**end], &**body, Held::Body),
            Node::ForEach {
                collection, body, ..
            } => (vec![&**collection], &**body, Held::Body),
            Node::FnDef(def, _) => (Vec::new(), &*def.body, Held::Nothing),
            Node::Closure(data, _) => (Vec::new(), &*data.body, Held::Nothing),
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
