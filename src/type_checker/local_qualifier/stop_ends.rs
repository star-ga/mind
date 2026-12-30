// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The end of a function whose result type has no empty value: a run that reaches it stops the
//! program, as a failed `assert` does, with a line that names the function.
//!
//! [`empty_ends::close`] writes the empty value of a type at each end that gives none, and in each
//! `return;`. A `Result`, a reference and an enum whose first variant has a payload have none. Such
//! a function gets a result type that has one while the ends are written, and the stop takes the
//! place of each value that was written for it.

use std::collections::BTreeMap;

use super::empty_ends::{self, Closed};
use crate::ast::{FnDefData, Literal, Module, Node, Span, TypeAnn};
use crate::eval::closures::node_children_mut;

/// `module` with a value or a stop at each end that gives none. [`Closed::refused`] names an end
/// that this pass does not write.
pub(super) fn close(module: &Module) -> Closed {
    let closed = empty_ends::close(module);
    match closed.refused.and_then(|end| with_stops(module, end)) {
        Some(module) => Closed {
            module: Some(module),
            refused: None,
        },
        None => closed,
    }
}

fn with_stops(module: &Module, first: Span) -> Option<Module> {
    let mut marked = module.clone();
    let mut own = BTreeMap::new();
    let (mut refused, mut written) = (Some(first), None);
    while let Some(end) = refused {
        let at = function_at(&mut marked, end)?;
        let ty = functions(&mut marked.items)[at].ret_type.replace(mark());
        own.insert(at, ty);
        let closed = empty_ends::close(&marked);
        (refused, written) = (closed.refused, closed.module);
    }
    let mut written = written?;
    for (at, def) in functions(&mut written.items).into_iter().enumerate() {
        if let Some(ty) = own.remove(&at) {
            def.ret_type = ty;
            let why = format!(
                "the function `{}` came to its end without a value",
                def.name
            );
            def.body.iter_mut().for_each(|node| stop(node, &why));
        }
    }
    // An end that is still open here has no stop, so the module stays refused.
    let last = empty_ends::close(&written);
    match last.refused {
        Some(_) => None,
        None => Some(last.module.unwrap_or(written)),
    }
}

/// The type of the marked functions. No source has a tuple of one part.
fn mark() -> TypeAnn {
    TypeAnn::Tuple {
        elements: vec![TypeAnn::ScalarI64],
    }
}

/// The functions of `items` in the order of the text.
fn functions(items: &mut [Node]) -> Vec<&mut FnDefData> {
    let mut found = Vec::new();
    for item in items {
        match item {
            Node::FnDef(def, _) => found.push(&mut **def),
            Node::Block { stmts, .. } => found.extend(functions(stmts)),
            Node::ImplBlock { methods, .. } => found.extend(functions(methods)),
            _ => {}
        }
    }
    found
}

/// The function that is refused for its last statement at `end`. Bodies without a statement have
/// one place, and so have the copies of a generic function: each is asked with the others marked.
fn function_at(module: &mut Module, end: Span) -> Option<usize> {
    let ends_there = |def: &FnDefData| {
        def.body.last().map_or(Span::new(0, 0), Node::span) == end
            && (def.ret_type.as_ref()).is_some_and(|ty| *ty != mark())
    };
    let same: Vec<usize> = (functions(&mut module.items).iter().enumerate())
        .filter(|(_, def)| ends_there(def))
        .map(|(at, _)| at)
        .collect();
    if let [only] = same[..] {
        return Some(only);
    }
    same.iter().copied().find(|asked| {
        let mut probe = module.clone();
        let mut defs = functions(&mut probe.items);
        for at in same.iter().filter(|at| *at != asked) {
            defs[*at].ret_type = Some(mark());
        }
        empty_ends::close(&probe).refused == Some(end)
    })
}

/// Each value of the type `mark()` in `node` becomes the stop. The pass gives such a value and its
/// part one place, which no text does.
fn stop(node: &mut Node, why: &str) {
    if let Node::Tuple { elements, span } = node
        && matches!(&elements[..], [Node::Lit(Literal::Int(0), at)] if at == span)
    {
        let span = *span;
        *node = Node::Assert {
            cond: Box::new(Node::Lit(Literal::Int(0), span)),
            msg: Some(why.to_string()),
            span,
        };
        return;
    }
    for part in node_children_mut(node) {
        stop(part, why);
    }
}
