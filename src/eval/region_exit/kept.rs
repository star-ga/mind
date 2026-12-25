// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A region that keeps an insert or an append beside its other exits: its body is one block, which
//! the lowering takes as the branch of an `if`.

use super::{Refusal, several};
use crate::ast::{Node, Span};
use crate::ir::{IRModule, Instr, ValueId};
use crate::type_checker::nerve_walk::any;

/// Make the body of `region` one block, or refuse it when it keeps no insert and no append. `read`:
/// what it assigns and the code after it reads.
pub(super) fn block(region: &mut Node, read: &[String]) -> Result<(), Refusal> {
    let insert =
        |node: &Node| matches!(node, Node::Assign { value, span, .. } if of_place(value, *span));
    let span = region.span();
    if !any(region, &insert) {
        return Err(several(span, read));
    }
    if let Node::Region { body, .. } = region {
        let stmts = std::mem::take(body);
        body.push(Node::Block { stmts, span });
    }
    Ok(())
}

/// Did `int_types::rebind` write the assignment of `value` at `span`? Its span is that of the
/// place, the receiver or the first argument; a statement of the program starts before both.
fn of_place(value: &Node, span: Span) -> bool {
    let mut place = match value {
        Node::MethodCall { receiver, .. } => Some(&**receiver),
        Node::Call { args, .. } => args.first(),
        _ => None,
    };
    while let Some(node) = place {
        if node.span() == span {
            return true;
        }
        place = match node {
            Node::Paren(inner, _) | Node::Ref { inner, .. } => Some(&**inner),
            _ => None,
        };
    }
    false
}

/// The ids of the enter and the exit of a region. A region that `block` made one block takes them
/// in the opposite order: only its exits leave it, never a `let` of a region of the program.
pub(in crate::eval) fn ids(ir: &mut IRModule, body: &[Node], region: Span) -> (ValueId, ValueId) {
    let (first, second) = (ir.fresh(), ir.fresh());
    match body {
        [Node::Block { span, .. }] if *span == region => (second, first),
        _ => (first, second),
    }
}

/// The statement of a region of `ids` whose exits leave the region.
pub(in crate::eval) fn carried(instr: &Instr) -> Option<&Instr> {
    match instr {
        Instr::Region {
            body,
            enter_id,
            exit_id,
            ..
        } if exit_id < enter_id => body.last(),
        _ => None,
    }
}
